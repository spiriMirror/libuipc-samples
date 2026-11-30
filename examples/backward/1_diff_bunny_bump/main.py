"""Optimize the first bunny's initial velocity to move the second bunny."""

import argparse
import json
from pathlib import Path
import platform
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch
import uipc
from uipc import Engine, Logger, Scene, Transform, World, builtin, view
from uipc.geometry import SimplicialComplexIO, label_surface, label_triangle_orient, ground
from uipc.constitution import AffineBodyConstitution
from uipc.torch import DiffSimModule, DiffSimParameter, DiffSimLR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example_runtime import RejectedTrial

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT.parents[1] / "output" / "examples" / "backward"


def main(argv=None):
    name = "1_diff_bunny_bump"
    args = prepare(parser(__doc__, frames=25, inner=3).parse_args(argv), name)

    cfg = Scene.default_config()
    cfg["dt"] = args.dt
    cfg["gravity"] = [[0.0], [-10.0], [0.0]]
    cfg["contact"]["enable"] = True
    cfg["contact"]["friction"]["enable"] = False
    cfg["contact"]["d_hat"] = 0.01
    cfg["newton"]["semi_implicit"]["enable"] = 0
    cfg["newton"]["velocity_tol"] = args.newton_tol
    cfg["newton"]["velocity_tol_relative"] = 0.0
    cfg["linear_system"]["tol_rate"] = 1e-10
    cfg["diff_sim"]["linear_system"]["tol_rate"] = args.adjoint_tol
    scene = Scene(cfg)
    scene.contact_tabular().default_model(0.3, args.resistance)
    t = Transform.Identity()
    t.scale(0.23)
    mesh = SimplicialComplexIO(t).read(str(args.assets / "sim_data/tetmesh/bunny0.msh"))
    label_surface(mesh)
    label_triangle_orient(mesh)
    AffineBodyConstitution().apply_to(mesh, 1e8, 1000.0)
    mass = 1000.0 * tet_volume(mesh)
    first = mesh.copy()
    velocity = attribute(first.instances(), builtin.velocity, np.zeros((4, 4)))
    view(velocity)[0, 0, 3] = 4.0
    # P[0] and P[1] control the striker's initial x and z velocities.
    # An entry of -1 leaves that component unchanged.
    ids = -np.ones((4, 4), dtype=np.int32)
    ids[0, 3], ids[2, 3] = 0, 1
    first.instances().create("diff/velocity", ids)
    scene.objects().create("striker").geometries().create(first)
    second = mesh.copy()
    view(second.transforms())[0, 0, 3] = 1.0
    body, _ = scene.objects().create("receiver").geometries().create(second)
    scene.objects().create("ground").geometries().create(ground(-0.2))
    parameters = DiffSimParameter(scene, size=2)
    with torch.no_grad():
        parameters.U().copy_(torch.as_tensor([4.0, 0.0], dtype=torch.float64).reshape(-1))
        parameters.sync()
    target = torch.tensor([2.0, 0.0, 0.0], dtype=torch.float64)

    engine_config = Engine.default_config()
    engine_config["gpu"]["device"] = args.gpu
    engine_config["extras"]["gui"]["enable"] = not args.headless
    engine = Engine("cuda", str(args.output / "world"), engine_config)
    world = World(engine)
    world.init(scene)
    if not world.is_valid():
        raise RuntimeError("Scene initialization failed; see the native run directory")

    def select(info):
        if not engine.frame_stats()["converged"]:
            raise RejectedTrial(f"Forward frame {info.frame()} did not converge")
        return (
            torch.arange(offset(body), offset(body) + 3, dtype=torch.int32)
            if info.frame() == args.frames
            else None
        )

    model = DiffSimModule(world, end_frame=args.frames, parm=parameters, dof_select=select)

    def objective():
        x = model()
        loss = 10 * mass * (x - target).square().sum()
        return loss, x

    example = SimpleNamespace(
        name=name, args=args, scene=scene, engine=engine, world=world,
        module=model, parameter=parameters, objective=objective,
        metadata=dict(
            parameter="initial velocity x/z",
            target_translation=target.tolist(),
            loss="10 * receiver_mass * squared translation error",
        ),
        targets=np.array([[2.0, 0.0, 0.0]]),
        slots=[body],
        design_check=None, extra_report=None, design_projector=None,
    )

    example.initial_design = parameters.U().detach().clone()
    example.trace = []
    example.forward_evaluations = example.backward_evaluations = 0
    example.fd_status = example.initial_objective = None
    example.optimizer_scale = 1.0
    example.evaluate = lambda grad=False: evaluate(example, grad)
    example.restore = lambda design: restore(example, design)
    example.optimize_once = lambda: optimize_once(example)
    if example.args.headless:
        example.initial_objective = example.evaluate()[0].item()
        print(f"Initial loss: {example.initial_objective:.12g}", flush=True)
    fd, completed = None, 0
    if args.fd:
        from example_runtime import check_before_optimization

        fd, completed = check_before_optimization(example)
    if fd is not None and not example.fd_status["passed"]:
        report(example, fd)
        raise RuntimeError(
            f"Finite-difference check failed; see {example.args.output / 'results.json'}"
        )
    if example.args.headless:
        for _ in range(completed, example.args.epochs):
            example.optimize_once()
        report(example, fd)
    else:
        show(example)
        report(example, fd)
    print(f"Results: {example.args.output}", flush=True)
    return 0


def optimize_once(example):
    args, parameters = example.args, example.parameter
    if args.optimizer == "pure_gradient_descent":
        from pure_gradient_descent import pure_gradient_descent_step

        return pure_gradient_descent_step(example)

    initial = parameters.U().detach().clone()
    try:
        before = example.evaluate()[0].item()
        rejected = []
        for attempt in range(8):
            # Restart from the accepted design when a trial cannot be used.
            example.restore(initial)
            rate = args.lr * (0.5**attempt)
            fallback = attempt > 0
            inner_iterations = 1 if fallback else args.inner_iterations
            optimizer = torch.optim.LBFGS(
                example.module.parameters(), lr=rate, max_iter=inner_iterations,
                max_eval=max(12, 2 * args.inner_iterations), history_size=10,
                line_search_fn=None if fallback else "strong_wolfe",
                tolerance_grad=1e-12, tolerance_change=1e-15,
            )
            feasibility = DiffSimLR(example.module, optimizer)

            def closure():
                optimizer.zero_grad()
                loss, _ = example.evaluate(grad=True)
                scaled_loss = loss * example.optimizer_scale
                scaled_loss.backward()
                example.backward_evaluations += 1
                if parameters.U().grad is None or not torch.isfinite(parameters.U().grad).all():
                    raise RuntimeError("Nonfinite or missing physical gradient")
                return scaled_loss

            try:
                optimizer.step(closure)
                if example.design_projector:
                    example.restore(example.design_projector(parameters.U().detach()))
                after = example.evaluate()[0].item()
                if after > before + 1e-10 * max(1.0, abs(before)):
                    raise RuntimeError(f"Trial increased the objective from {before} to {after}")
                record = dict(
                    before=before, after=after, learning_rate=rate, inner_iterations=inner_iterations,
                    method="gradient_backtracking" if fallback else "lbfgs",
                    rejected_trials=rejected, design=parameters.U().detach().tolist(),
                    physical_parameters=parameters.physical_values().detach().tolist(),
                )
                example.world.retrieve()
                example.trace.append(record)
                print(json.dumps({
                    "before": before, "after": after, "learning_rate": rate, "rejected_trials": rejected,
                    "parameter_count": len(record["design"]),
                    "physical_preview": record["physical_parameters"][:6],
                }), flush=True)
                return record
            except (RuntimeError, ValueError, uipc.Exception) as error:
                rejected.append(str(error).splitlines()[0])
            finally:
                feasibility._hook.remove()
        raise RuntimeError("No acceptable optimization step after eight retries: " + "; ".join(rejected))
    except Exception:
        if example.world.is_valid():
            example.restore(initial)
            example.world.retrieve()
        raise


def show(example):
    import polyscope as ps
    from polyscope import imgui
    from uipc.gui import SceneGUI

    ps.set_program_name(example.name)
    ps.init()
    ps.set_up_dir("y_up")
    gui = SceneGUI(example.scene, surf_type="split")
    gui.register()
    if example.targets is not None:
        target = ps.register_point_cloud("Target", np.asarray(example.targets).reshape(-1, 3))
        target.set_color((0.9, 0.15, 0.15))
        target.set_radius(0.015, relative=True)

    def fit_view():
        ps.update_scene_extents()
        lo, hi = map(np.asarray, ps.get_bounding_box())
        center = (lo + hi) / 2
        diagonal = max(float(np.linalg.norm(hi - lo)), 1e-3)
        direction = np.array([1.0, 0.7, 2.0])
        direction /= np.linalg.norm(direction)
        ps.look_at(center + 2 * diagonal * direction, center)

    # Fit all objects with space for the controls. Optimization preserves
    # the user's camera unless Fit View is selected.
    fit_view()
    state = dict(run=False, error="", loss=None, smoke_phase=0, actions=[])

    def update():
        imgui.TextUnformatted(f"Frame: {example.world.frame()} / {example.args.frames}")
        physical = example.parameter.physical_values().detach()
        preview = ", ".join(f"{v:.6g}" for v in physical[:6].tolist())
        imgui.TextUnformatted(
            f"Parameters: {preview}"
            + (f" ... ({physical.numel()} entries)" if physical.numel() > 6 else "")
        )
        if state["loss"] is not None:
            imgui.TextUnformatted(f"Loss: {state['loss']:.8g}")
        try:
            if imgui.Button("Fit View"):
                fit_view()
            phase = state["smoke_phase"] if example.args.gui_smoke else -1
            if imgui.Button("Run / Stop") or phase == 0:
                state["run"] = not state["run"]
                if state["run"]:
                    reset(example)
                    gui.update()
                    state["actions"].append("run")
            if imgui.Button("Reset") or phase == 1:
                state["run"] = False
                reset(example)
                gui.update()
                state["actions"].append("reset")
            optimize = imgui.Button("Optimize")
            if phase == 2:
                optimize = True
            if optimize:
                state["run"] = False
                state["loss"] = example.optimize_once()["after"]
                gui.update()
                state["actions"].append("optimize")
                example.metadata["gui_actions"] = list(state["actions"])
                report(example)
            if state["run"]:
                if example.world.frame() < example.args.frames:
                    example.world.advance()
                    if not example.world.is_valid() or not example.engine.frame_stats()["converged"]:
                        raise RuntimeError(f"Preview failed at frame {example.world.frame()}")
                    example.world.retrieve()
                    gui.update()
                else:
                    state["run"] = False
            state["smoke_phase"] += 1
        except Exception as error:
            state["error"] = str(error).splitlines()[0]
            state["run"] = False
            if example.args.gui_smoke:
                raise
        if state["error"]:
            imgui.TextUnformatted(state["error"])

    ps.set_user_callback(update)
    ps.show(forFrames=6 if example.args.gui_smoke else None)
    if example.args.gui_smoke:
        if state["error"] or state["actions"] != ["run", "reset", "optimize"]:
            raise RuntimeError(f"GUI smoke did not complete its actions: {state}")
        ps.screenshot(str(example.args.output / "viewer.png"), include_UI=True)
    ps.remove_all_structures()


# Workspace and evidence for this script.
def evaluate(example, grad=False):
    if example.design_check:
        example.design_check()
    with torch.set_grad_enabled(grad):
        value, output = example.objective()
    example.forward_evaluations += 1
    if value.ndim != 0:
        raise RuntimeError("The objective must be a scalar")
    if not bool(torch.isfinite(value)):
        raise RejectedTrial("The objective must be finite")
    return value, output

def restore(example, design):
    recover_initial_frame(example)
    with torch.no_grad():
        previous = example.parameter.U().detach().clone()
        try:
            example.parameter.U().copy_(design)
            if example.design_check:
                example.design_check()
            example.parameter.sync()
        except Exception:
            example.parameter.U().copy_(previous)
            raise

def recover_initial_frame(example):
    if not example.world.recover(0) or example.world.frame() != 0:
        raise RuntimeError("Could not recover the simulation checkpoint at frame 0")

def reset(example):
    recover_initial_frame(example)
    example.parameter.sync()
    example.world.retrieve()


def report(example, fd=None):
    value, output = example.evaluate()
    example.world.retrieve()
    record = dict(
        name=example.name,
        frames=example.args.frames,
        dt=example.args.dt,
        backend_version=uipc.__version__,
        torch_version=torch.__version__,
        python_version=platform.python_version(),
        configuration={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(example.args).items()
        },
        metadata=example.metadata,
        initial_design=example.initial_design.tolist(),
        design=example.parameter.U().detach().tolist(),
        physical_parameters=example.parameter.physical_values().detach().tolist(),
        final_loss=value.item(),
        initial_loss=(
            example.initial_objective
            if example.initial_objective is not None
            else (example.trace[0]["before"] if example.trace else None)
        ),
        observed_dofs=output.detach().tolist(),
        finite_differences=fd,
        finite_difference_status=example.fd_status,
        optimization=example.trace,
        forward_evaluations=example.forward_evaluations,
        backward_evaluations=example.backward_evaluations,
    )
    record["optimizer_objective_scale"] = example.optimizer_scale
    if example.extra_report:
        record.update(example.extra_report(output))
    (example.args.output / "results.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    if example.slots:
        transforms = {
            str(i): np.array(view(slot.geometry().transforms()), copy=True)
            for i, slot in enumerate(example.slots)
        }
        np.savez(example.args.output / "final_transforms.npz", **transforms)
    return record


def parser(description, *, frames, dt=0.01, inner=10):
    cli = argparse.ArgumentParser(description=description)
    display = cli.add_mutually_exclusive_group()
    display.add_argument("--headless", action="store_true")
    display.add_argument("--gui", action="store_true")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--assets", type=Path, default=ROOT / "assets")
    cli.add_argument("--optimizer", choices=("default", "pure_gradient_descent"), default="default")
    for name, kind, default in (
        ("frames", int, frames), ("dt", float, dt), ("epochs", int, 3),
        ("inner-iterations", int, inner), ("lr", float, 1.0), ("gpu", int, 0),
        ("resistance", float, 1e9), ("newton-tol", float, 1e-8),
        ("adjoint-tol", float, 1e-14), ("search-radius", float, 1.0),
        ("fd-atol", float, 5e-6), ("fd-rtol", float, 2e-3),
        ("fd-max-probes", int, 7), ("fd-directions", int, 3),
    ):
        cli.add_argument("--" + name, type=kind, default=default)
    cli.add_argument("--fd-steps", type=float, nargs="+", default=[1e-4, 3e-5])
    for name in ("verbose", "fd", "fd-after-first-step", "gui-smoke"):
        cli.add_argument("--" + name, action="store_true")
    return cli


def reserve_run_directory(requested, default):
    run = (requested or default).resolve()
    run.parent.mkdir(parents=True, exist_ok=True)
    if requested is None:
        try:
            run.mkdir()
        except FileExistsError:
            run = Path(tempfile.mkdtemp(prefix=run.name + "-", dir=run.parent))
    else:
        run.mkdir(exist_ok=True)
        if any(run.iterdir()):
            raise FileExistsError(f"Refusing to overwrite an existing run: {run}")
    # An explicit empty directory can otherwise be selected twice before the
    # first Engine has written anything. Only one process can claim it.
    (run / ".uipc-run").touch(exist_ok=False)
    return run


def prepare(args, name):
    if args.headless and args.gui_smoke:
        raise ValueError("gui-smoke requires the interactive viewer")
    if args.fd_after_first_step:
        if not args.headless or args.epochs < 1:
            raise ValueError("fd-after-first-step requires headless mode and at least one epoch")
        args.fd = True
    if args.frames < 1 or args.epochs < 0 or args.inner_iterations < 1:
        raise ValueError("frames/inner-iterations must be positive and epochs nonnegative")
    if not np.isfinite(args.search_radius) or args.search_radius <= 0:
        raise ValueError("search-radius must be finite and positive")
    controls = np.array([args.dt, args.lr, args.newton_tol], dtype=float)
    if not np.isfinite(controls).all() or np.any(controls <= 0):
        raise ValueError("dt, lr and newton-tol must be finite and positive")
    if not np.isfinite(args.adjoint_tol) or not 0 < args.adjoint_tol < 1:
        raise ValueError("adjoint-tol must be finite and strictly between zero and one")
    if not np.isfinite(args.resistance) or args.resistance < 0:
        raise ValueError("Differentiation requires a finite nonnegative contact resistance")
    if args.gpu < 0 or any(not np.isfinite(step) or step <= 0 for step in args.fd_steps):
        raise ValueError("GPU index must be nonnegative and FD steps positive")
    tolerances = np.array([args.fd_atol, args.fd_rtol])
    if not np.isfinite(tolerances).all() or np.any(tolerances < 0) or not np.any(tolerances > 0):
        raise ValueError("FD tolerances must be finite and nonnegative, with at least one positive")
    if args.fd_directions < 1:
        raise ValueError("fd-directions must be positive")
    if args.fd_max_probes < 2:
        raise ValueError("fd-max-probes must be at least two")
    args.assets = args.assets.resolve()
    if not args.assets.is_dir():
        raise FileNotFoundError(f"Assets directory not found: {args.assets}")
    args.output = reserve_run_directory(
        args.output, OUTPUT_ROOT / name / time.strftime("%Y%m%d-%H%M%S")
    )
    Logger.set_level(Logger.Level.Info if args.verbose else Logger.Level.Warn)
    return args


def attribute(collection, name, value):
    found = collection.find(name)
    return found if found is not None else collection.create(name, value)


def offset(slot):
    return int(np.asarray(view(slot.geometry().meta().find(builtin.dof_offset))).reshape(-1)[0])


def tet_volume(mesh):
    x = np.asarray(view(mesh.positions())).reshape(-1, 3)
    t = np.asarray(view(mesh.tetrahedra().topo())).reshape(-1, 4)
    edges = np.stack([x[t[:, j]] - x[t[:, 0]] for j in (1, 2, 3)], axis=-1)
    return float(np.abs(np.linalg.det(edges)).sum() / 6)

if __name__ == "__main__":
    raise SystemExit(main())

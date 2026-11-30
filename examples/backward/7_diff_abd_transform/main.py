"""Initial-position optimization using the original footprint-containment loss."""

import argparse
from itertools import product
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
from uipc import Engine, Logger, Scene, World, builtin, view
from uipc.geometry import SimplicialComplexIO, label_surface, ground
from uipc.constitution import AffineBodyConstitution
from uipc.torch import DiffSimModule, DiffSimParameter, DiffSimLR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example_runtime import RejectedTrial

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT.parents[1] / "output" / "examples" / "backward"


def main(argv=None):
    name = "7_diff_abd_transform"
    args = prepare(parse_args(argv), name)

    if args.sample_every <= 0 or not (0 <= args.offset_frame < args.frames):
        raise ValueError("Invalid sampling interval or offset frame")
    folder = (
        args.mesh_dir or Path(__file__).resolve().parent / "data/layer_layout" / args.layout
    ).resolve()
    paths = sorted(folder.glob("*.obj"))
    if not paths:
        raise FileNotFoundError(f"No OBJ layout meshes found in {folder}")
    cfg = Scene.default_config()
    cfg["dt"] = args.dt
    cfg["gravity"] = [[0.0], [-9.81], [0.0]]
    cfg["contact"]["enable"] = True
    cfg["contact"]["friction"]["enable"] = True
    cfg["contact"]["d_hat"] = 0.001
    cfg["newton"]["semi_implicit"]["enable"] = 0
    cfg["newton"]["velocity_tol"] = args.newton_tol
    cfg["newton"]["velocity_tol_relative"] = 0.0
    cfg["linear_system"]["tol_rate"] = 1e-10
    cfg["diff_sim"]["linear_system"]["tol_rate"] = args.adjoint_tol
    scene = Scene(cfg)
    scene.contact_tabular().default_model(0.1, args.resistance)
    bodies, boxes, names, bounds = [], [], [], []
    for i, path in enumerate(paths):
        mesh = SimplicialComplexIO().read(str(path))
        label_surface(mesh)
        AffineBodyConstitution().apply_to(mesh, 1e8, args.rho)
        view(mesh.instances().find(builtin.is_dynamic))[:] = 0
        # P[2*i] and P[2*i+1] move this body along x and z at frame zero.
        ids = -np.ones((4, 4), dtype=np.int32)
        ids[0, 3], ids[2, 3] = 2 * i, 2 * i + 1
        mesh.instances().create("diff/transform", ids)
        group = scene.contact_tabular().create(path.stem)
        group.apply_to(mesh)
        scene.contact_tabular().insert(group, group, 0.0, 0.0, False)
        vertices = np.asarray(view(mesh.positions())).reshape(-1, 3)
        lo, hi = vertices.min(0), vertices.max(0)
        boxes.append(np.array(list(product(*zip(lo, hi)))))
        bounds.append((lo, hi))
        names.append(path.stem)
        body, _ = scene.objects().create(path.stem).geometries().create(mesh)
        bodies.append(body)
    if args.reference_object:
        if args.reference_object not in names:
            raise ValueError(f"Reference object {args.reference_object!r} not in {names}")
        reference = names.index(args.reference_object)
    elif "block1" in names:
        reference = names.index("block1")
    else:
        # Bundled scene names are not uniform. The lowest object with the
        # largest footprint is the default support, and is reported explicitly.
        reference = min(
            range(len(names)),
            key=lambda i: (
                round(float(bounds[i][0][1]), 6),
                -float(np.prod((bounds[i][1] - bounds[i][0])[[0, 2]])),
            ),
        )
    scene.objects().create("ground").geometries().create(ground(args.ground))
    parameters = DiffSimParameter(scene, size=2 * len(bodies))
    with torch.no_grad():
        parameters.U().copy_(torch.as_tensor(np.zeros(2 * len(bodies)), dtype=torch.float64).reshape(-1))
        parameters.sync()
    sample_frames = list(
        range(args.offset_frame + args.sample_every, args.frames + 1, args.sample_every)
    ) or [args.frames]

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
        if info.frame() not in sample_frames:
            return None
        return torch.cat(
            [torch.arange(offset(body), offset(body) + 12, dtype=torch.int32) for body in bodies]
        )

    model = DiffSimModule(world, end_frame=args.frames, parm=parameters, dof_select=select)

    def objective():
        x = model()
        q = x.reshape(len(sample_frames), len(bodies), 12)
        corners = torch.stack([affine_points(q[:, i], box) for i, box in enumerate(boxes)], dim=1)
        lower, upper = corners.amin(dim=2)[..., [0, 2]], corners.amax(dim=2)[..., [0, 2]]
        ref_lo, ref_hi = lower[:, reference : reference + 1], upper[:, reference : reference + 1]
        loss = sum(
            torch.relu(term).square().sum()
            for term in (ref_lo - lower, lower - ref_hi, ref_lo - upper, upper - ref_hi)
        )
        return loss, x

    example = SimpleNamespace(
        name=name, args=args, scene=scene, engine=engine, world=world,
        module=model, parameter=parameters, objective=objective,
        metadata=dict(
            parameter="initial x/z translations",
            layout=args.layout,
            mesh_directory=str(folder),
            objects=names,
            reference_object=names[reference],
            sample_frames=sample_frames,
            quasi_static_predictor=True,
            loss="sampled x/z AABB containment relative to the reference object",
        ),
        slots=bodies,
        targets=None, design_check=None, extra_report=None, design_projector=None,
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
            inner_iterations = args.inner_iterations
            optimizer = torch.optim.Adamax(example.module.parameters(), lr=rate)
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
                for _ in range(inner_iterations):
                    optimizer.step(closure)
                if example.design_projector:
                    example.restore(example.design_projector(parameters.U().detach()))
                after = example.evaluate()[0].item()
                if after > before + 1e-10 * max(1.0, abs(before)):
                    raise RuntimeError(f"Trial increased the objective from {before} to {after}")
                record = dict(
                    before=before, after=after, learning_rate=rate, inner_iterations=inner_iterations,
                    method="adamax",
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


def parse_args(argv=None):
    cli = parser(
        "Optimize initial x/z translations of a physical mesh layout.",
        frames=200,
        dt=0.03,
        inner=10,
    )
    cli.set_defaults(lr=0.01, newton_tol=1e-10)
    cli.add_argument("--layout", "--exp_name", "--scene_name", dest="layout", default="cube")
    cli.add_argument("--mesh-dir", type=Path, help="Override the bundled layout directory")
    cli.add_argument(
        "--reference-object", help="Reference footprint object; auto-selected if omitted"
    )
    cli.add_argument("--ground", "--ground_y_value", type=float, default=-1.1)
    cli.add_argument("--sample-every", "--optim_frame_interval", type=int, default=10)
    cli.add_argument("--offset-frame", "--offset_frame", type=int, default=0)
    cli.add_argument("--rho", type=float, default=1000.0)
    cli.add_argument("--phys_optim", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--gui_flag", dest="gui", action="store_true", help=argparse.SUPPRESS)
    for old, dest, kind in [
        ("--gpu_id", "gpu", int),
        ("--time_step", "dt", float),
        ("--end_frame", "frames", int),
        ("--phys_lr", "lr", float),
        ("--total_opt_epoch", "inner_iterations", int),
        ("--total_random_attempt", "epochs", int),
        ("--phys_result_folder", "output", Path),
    ]:
        cli.add_argument(
            old, dest=dest, type=kind, default=argparse.SUPPRESS, help=argparse.SUPPRESS
        )
    return cli.parse_args(argv)


def offset(slot):
    return int(np.asarray(view(slot.geometry().meta().find(builtin.dof_offset))).reshape(-1)[0])


def affine_points(q, points):
    """Native libuipc stores q=(translation, row0(A), row1(A), row2(A))."""
    return q[..., :3].unsqueeze(-2) + torch.einsum(
        "...ij,vj->...vi",
        q[..., 3:].reshape(*q.shape[:-1], 3, 3),
        torch.as_tensor(points, dtype=q.dtype, device=q.device),
    )

if __name__ == "__main__":
    raise SystemExit(main())

"""Fit the deformable body's material to its reference surface trajectory."""

import argparse
import copy
from dataclasses import dataclass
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
from uipc.constitution import (
    StableNeoHookean,
    NeoHookeanShell,
    LinearElasticShell,
    ElasticModuli,
    ElasticModuli2D,
    FiniteElementExternalForce,
)
from uipc.geometry import label_surface, label_triangle_orient
from uipc.torch import DiffSimModule, DiffSimParameter, DiffSimLR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example_runtime import RejectedTrial
from native_mesh import read_mesh, transformed, boundary_conditions

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT.parents[1] / "output" / "examples" / "backward"


def main(argv=None):
    folder = Path(__file__).resolve().parent
    args, opt, state, bodies = case_inputs(folder, argv)
    scene = make_fem_scene(args, state, bodies)

    # Bind the design before World.init reads the scene.
    # Bind one shared pair of Lamé coefficients per moving body.
    per_element = False
    selected = [b for b in bodies if not b.spec.get("is_obstacle", False) and not b.masks.all()]
    counts = [len(b.mesh.cells) if per_element else 1 for b in selected]
    total = sum(counts)
    initial_lambda, initial_mu = [], []
    cursor = 0
    shifted = np.zeros(total, dtype=np.float64)
    for body, count in zip(selected, counts):
        lam, mu = lame(body.material, body.mesh.dim)
        initial_lambda.extend([np.log(lam)] * count)
        initial_mu.extend([np.log(mu)] * count)
        indices = np.arange(cursor, cursor + count, dtype=np.int32)
        if not per_element:
            indices = np.repeat(indices, len(body.mesh.cells))
        body.physical_lambda = indices.astype(np.int64)
        body.physical_mu = (indices + total).astype(np.int64)
        shifted[cursor : cursor + count] = int(body.mesh.dim == 3)
        cursor += count
    raw = opt["parameters"][0].get("initial")
    if raw is not None:
        if len(raw) == 2 * len(bodies):
            chosen = [next(i for i, other in enumerate(bodies) if other is b) for b in selected]
            initial_lambda = [raw[i] for i in chosen]
            initial_mu = [raw[len(bodies) + i] for i in chosen]
        elif len(raw) == 2 * total:
            initial_lambda, initial_mu = raw[:total], raw[total:]
        else:
            raise ValueError("Unexpected initial material parameter layout")
    bounds = opt.get("solver", {}).get("nonlinear", {}).get("box_constraints", {}).get("bounds")
    if bounds is not None and (len(bounds) != 2 or isinstance(bounds[0], list)):
        bounds = None
    initial, log_map = bounded_logs(initial_lambda + initial_mu, bounds)

    def material_from_design(u):
        values = torch.exp(log_map(u))
        return torch.cat(
            [values[:total] + tensor(shifted, values) * values[total:], values[total:]]
        )

    binding = dict(
        mode="per-element Lame coefficients" if per_element else "per-body Lame coefficients",
        lambda_convention="3-D native lambda=lambda_Lame+mu; 2-D native lambda=lambda_Lame",
        log_bounds=bounds,
        physical_parameter_count=2 * total,
    )
    # The first half of P contains native lambda; the second half contains mu.
    # Each selected element binds to one index in each half.
    for body in bodies:
        if body.physical_lambda is None:
            continue
        elements = body.current.tetrahedra() if body.mesh.dim == 3 else body.current.triangles()
        lambda_indices = elements.create("diff/lambda", -1)
        mu_indices = elements.create("diff/mu", -1)
        view(lambda_indices).reshape(-1)[:] = body.physical_lambda
        view(mu_indices).reshape(-1)[:] = body.physical_mu
    parameters = DiffSimParameter(scene, size=len(initial), u2p=material_from_design)
    with torch.no_grad():
        parameters.U().copy_(torch.as_tensor(initial, dtype=torch.float64).reshape(-1))
        parameters.sync()
    cursor = 0
    for i, b in enumerate(bodies):
        b.slot, _ = (
            scene.objects().create(f"body-{b.tag}-{i}").geometries().create(b.current, b.rest)
        )
        b.slice = slice(cursor, cursor + len(b.mesh.x))
        cursor += len(b.mesh.x)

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
        # Observe all vertex positions at each frame for the loss and mesh checks.
        return torch.cat(
            [
                torch.arange(dof_offset(b.slot), dof_offset(b.slot) + 3 * len(b.mesh.x), dtype=torch.int32)
                for b in bodies
            ]
        )

    model = DiffSimModule(world, end_frame=args.frames, parm=parameters, dof_select=select)

    reference = reference_trajectory(folder, args, opt)
    tracking = opt["functionals"][0]
    measurements = Measurements(args, parameters, bodies, reference=reference)

    def objective():
        output = model()
        measurements.check_states(output)
        trace = measurements.parts(output)
        # Match the selected points on the reference trajectory.
        surface_tracking = time_loss(
            tracking, len(trace), args.dt,
            lambda frame: measurements.deformation_error(tracking["static_objective"], trace, frame),
        )
        loss = trace.sum() * 0 + surface_tracking
        return loss, output

    example = SimpleNamespace(
        name=folder.name, args=args, scene=scene, engine=engine, world=world,
        module=model, parameter=parameters, objective=objective,
        metadata=case_metadata(folder, args, state, bodies, binding),
        extra_report=lambda _: dict(objective_diagnostics=measurements.last_diagnostics),
        targets=None, slots=[], design_check=None, design_projector=None,
    )

    example.initial_design = parameters.U().detach().clone()
    example.trace = []
    example.forward_evaluations = example.backward_evaluations = 0
    example.fd_status = example.initial_objective = None
    example.optimizer_scale = 1.0
    example.evaluate = lambda grad=False: evaluate(example, grad)
    example.restore = lambda design: restore(example, design)
    example.optimize_once = lambda: optimize_once(example)
    # Scale the optimizer, not the loss reported or checked by finite differences.
    initial_loss = example.evaluate()[0].item()
    example.optimizer_scale = 1 / max(abs(initial_loss), 1e-12)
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


# Authored FEM input and this example's measurements.
@dataclass
class Body:
    mesh: object
    spec: dict
    material: dict
    masks: np.ndarray
    target: np.ndarray
    forces: np.ndarray
    regions: tuple
    tag: int
    scale: float
    current: object = None
    rest: object = None
    slot: object = None
    physical_lambda: np.ndarray | None = None
    physical_mu: np.ndarray | None = None
    shape_indices: np.ndarray | None = None
    slice: slice | None = None


def lame(material, dim):
    E, nu = float(material["E"]), float(material["nu"])
    mu = E / (2 * (1 + nu))
    lam = E * nu / (1 - nu * nu) if dim == 2 else E * nu / ((1 + nu) * (1 - 2 * nu))
    return lam, mu


def tensor(value, like=None):
    return torch.as_tensor(
        value, dtype=torch.float64, device=like.device if like is not None else None
    )


def material_for(spec, tag):
    value = spec["materials"]
    if isinstance(value, list):
        return next(v for v in value if v["id"] == tag)
    return value


def load_bodies(folder, state, thickness):
    bodies = []
    for i, g in enumerate(state["geometry"]):
        if not g.get("enabled", True):
            continue
        mesh = transformed(read_mesh(folder / g["mesh"]), g)
        masks, target, force, regions = boundary_conditions(
            mesh, g, state.get("boundary_conditions", {})
        )
        tag = int(g.get("volume_selection", i + 1))
        if mesh.dim == 2 and np.ptp(mesh.x[:, 2]) > 1e-10:
            raise ValueError("Planar baseline meshes must lie in an XY plane")
        bodies.append(
            Body(
                mesh,
                g,
                material_for(state, tag),
                masks,
                target,
                force,
                regions,
                tag,
                thickness if mesh.dim == 2 else 1.0,
            )
        )
    return bodies


def initial_guess(body):
    rest = body.mesh.x
    result = rest.copy()
    for axis in range(3):
        ids = np.flatnonzero(body.masks[:, axis])
        if len(ids) and np.any(body.target[ids, axis] != rest[ids, axis]):
            A = np.column_stack([np.ones(len(rest)), rest])
            coefficient = np.linalg.lstsq(
                A[ids], body.target[ids, axis] - rest[ids, axis], rcond=None
            )[0]
            result[:, axis] += A @ coefficient
            result[ids, axis] = body.target[ids, axis]
    return result


def case_inputs(
    folder, argv=None, *, default_dt=None, newton_tol=1e-8, adjoint_tol=1e-14, fd_steps=None
):
    """Read one authored FEM case and resolve its simulation controls."""
    opt = json.loads((folder / "opt.json").read_text(encoding="utf-8"))
    state = json.loads((folder / opt["states"][0]["path"]).read_text(encoding="utf-8"))
    static = "time" not in state
    cli = parser(f"Differentiable FEM example: {folder.name}", frames=8, inner=3)
    cli.set_defaults(
        frames=None, dt=None, resistance=None, newton_tol=newton_tol, adjoint_tol=adjoint_tol
    )
    source_fd = (
        opt.get("solver", {}).get("nonlinear", {}).get("advanced", {}).get("gradient_fd_eps")
    )
    if source_fd is not None:
        cli.set_defaults(fd_steps=[float(source_fd), 0.3 * float(source_fd)])
    if fd_steps is not None:
        cli.set_defaults(fd_steps=fd_steps)
    cli.add_argument("--preconditioner", choices=["diag", "mas"], default="mas")
    cli.add_argument(
        "--planar-thickness",
        type=float,
        default=1e-6,
        help="Positive planar thickness; membrane mass, loads and contact resistance scale together",
    )
    args = cli.parse_args(argv)
    if args.planar_thickness <= 0:
        raise ValueError("planar-thickness must be positive")
    bodies = load_bodies(folder, state, args.planar_thickness)
    if args.dt is None:
        if static:
            size = np.linalg.norm(np.ptp(np.concatenate([b.mesh.x for b in bodies]), axis=0))
            scale = max(
                np.sqrt(float(b.material.get("rho", 1.0)) / float(b.material["E"])) for b in bodies
            )
            args.dt = max(10 * size * scale, 0.001)
        else:
            args.dt = default_dt if default_dt is not None else float(state["time"]["dt"])
    if args.frames is None:
        args.frames = 8 if static else int(round(float(state["time"]["tend"]) / args.dt))
    if args.resistance is None:
        args.resistance = (
            float(state.get("solver", {}).get("contact", {}).get("barrier_stiffness", 1e5))
            / args.dt**2
        )
    return prepare(args, folder.name), opt, state, bodies


def case_metadata(folder, args, state, bodies, binding):
    return dict(
        source=folder.name,
        parameterization=binding,
        requested_resistance=args.resistance,
        planar_thickness=args.planar_thickness,
        static_relaxation="time" not in state,
        bodies=[
            dict(
                id=b.tag,
                vertices=len(b.mesh.x),
                elements=len(b.mesh.cells),
                source_material=b.material["type"],
                native_material=(
                    "StableNeoHookean"
                    if b.mesh.dim == 3
                    else (
                        "LinearElasticShell"
                        if b.material["type"] == "LinearElasticity"
                        else "NeoHookeanShell"
                    )
                ),
            )
            for b in bodies
        ],
        original_element_order=state.get("space", {}).get("discr_order", 1),
        native_element_order=1,
    )


def loss_weight(spec):
    return float(spec.get("weight", 1.0))


def bounded_logs(initial, limits):
    initial = np.asarray(initial, dtype=float)
    if limits is None:
        return initial, lambda u: u
    lo, hi = map(float, limits)
    fraction = (initial - lo) / (hi - lo)
    if np.any(fraction <= 0) or np.any(fraction >= 1):
        raise ValueError("Initial material must lie strictly inside the declared log bounds")
    return np.log(fraction / (1 - fraction)), lambda u: lo + (hi - lo) * torch.sigmoid(u)


def time_loss(spec, frame_count, dt, at_frame):
    """A terminal measurement or a time integral, as prescribed by the input."""
    if spec.get("integral_type", "uniform") == "final":
        value = at_frame(frame_count - 1)
    else:
        value = dt * torch.stack([at_frame(t) for t in range(frame_count)]).sum()
    return loss_weight(spec) * value


def make_fem_scene(args, state, bodies):
    """Create the constitutions and constraints from the case's mesh data."""
    rhs = state.get("boundary_conditions", {}).get("rhs", [0.0, 0.0, 0.0])
    gravity = -np.pad(np.asarray(rhs, dtype=float), (0, 3 - len(rhs)))
    cfg = Scene.default_config()
    cfg["dt"] = args.dt
    cfg["gravity"] = gravity.reshape(3, 1).tolist()
    cfg["contact"]["enable"] = state.get("contact", {}).get("enabled", False)
    cfg["contact"]["friction"]["enable"] = state.get("contact", {}).get("friction_coefficient", 0.0) != 0
    cfg["contact"]["d_hat"] = state.get("contact", {}).get("dhat", 0.001)
    cfg["newton"]["semi_implicit"]["enable"] = 0
    cfg["newton"]["velocity_tol"] = args.newton_tol
    cfg["newton"]["velocity_tol_relative"] = 0.0
    cfg["linear_system"]["tol_rate"] = 1e-10
    cfg["diff_sim"]["linear_system"]["tol_rate"] = args.adjoint_tol
    cfg["linear_system"]["fem_preconditioner"] = args.preconditioner
    scene = Scene(cfg)
    scale = min(b.scale for b in bodies)
    mu = state.get("contact", {}).get("friction_coefficient", 0.0)
    scene.contact_tabular().default_model(mu, args.resistance * scale)
    static = "time" not in state
    initial_velocities = {
        int(e["id"]): e["value"] for e in state.get("initial_conditions", {}).get("velocity", [])
    }
    for b in bodies:
        base = b.mesh.native()
        lam, mu = lame(b.material, b.mesh.dim)
        density = float(b.material.get("rho", 1.0))
        if b.mesh.dim == 3:
            StableNeoHookean().apply_to(base, ElasticModuli.lame(lam, mu), density)
        else:
            model = (
                LinearElasticShell()
                if b.material["type"] == "LinearElasticity"
                else NeoHookeanShell()
            )
            model.apply_to(base, ElasticModuli2D.lame(lam, mu), density, args.planar_thickness / 2)
        label_surface(base)
        if b.mesh.dim == 3:
            label_triangle_orient(base)
        b.current, b.rest = base.copy(), base.copy()
        view(b.current.positions()).reshape(-1, 3)[:] = initial_guess(b)
        view(b.current.vertices().find(builtin.is_fixed)).reshape(-1)[:] = b.masks.all(axis=1)
        if np.any(b.masks):
            masks = b.current.vertices().create("fixed_dofs", np.zeros(3, dtype=np.int32))
            view(masks).reshape(-1, 3)[:] = b.masks
        if static:
            view(b.current.vertices().find(builtin.is_dynamic))[:] = 0
        velocity = np.asarray(initial_velocities.get(b.tag, [0.0, 0.0, 0.0]), dtype=float)
        view(b.current.vertices().find(builtin.velocity)).reshape(-1, 3)[:] = np.pad(
            velocity, (0, 3 - len(velocity))
        )
        forces = b.forces * b.scale
        if np.any(forces):
            FiniteElementExternalForce().apply_to(b.current, np.zeros(3))
            view(b.current.vertices().find("external_force")).reshape(-1, 3)[:] = forces
            view(b.current.vertices().find("external_force/is_constrained")).reshape(-1)[:] = (
                np.any(forces != 0, axis=1)
            )
    return scene


def add_bodies(scene, bodies):
    """Add the geometry slots after binding the design variables."""
    cursor = 0
    for i, b in enumerate(bodies):
        b.slot, _ = (
            scene.objects().create(f"body-{b.tag}-{i}").geometries().create(b.current, b.rest)
        )
        b.slice = slice(cursor, cursor + len(b.mesh.x))
        cursor += len(b.mesh.x)


def reference_trajectory(folder, args, opt):
    """Generate a fixed target using the authored reference input."""
    print(f"Generating native reference: {args.frames} frames, dt={args.dt:g}", flush=True)
    state = json.loads((folder / opt["states"][1]["path"]).read_text(encoding="utf-8"))
    args = copy.copy(args)
    args.output = args.output / "reference"
    args.output.mkdir()
    bodies = load_bodies(folder, state, args.planar_thickness)
    scene = make_fem_scene(args, state, bodies)
    add_bodies(scene, bodies)
    engine_config = Engine.default_config()
    engine_config["gpu"]["device"] = args.gpu
    engine_config["extras"]["gui"]["enable"] = False
    engine = Engine("cuda", str(args.output / "world"), engine_config)
    world = World(engine)
    world.init(scene)
    if not world.is_valid():
        raise RuntimeError("Reference scene failed to initialize")
    frames = []
    for frame in range(1, args.frames + 1):
        world.advance()
        if not world.is_valid() or not engine.frame_stats()["converged"]:
            raise RuntimeError(f"Reference frame {frame} did not converge")
        world.retrieve()
        frames.append(
            torch.tensor(
                np.concatenate(
                    [
                        np.array(view(b.slot.geometry().positions()), copy=True).reshape(-1, 3)
                        for b in bodies
                    ]
                ),
                dtype=torch.float64,
            )
        )
    return torch.stack(frames), bodies


def dof_offset(slot):
    return int(np.asarray(view(slot.geometry().meta().find(builtin.dof_offset))).reshape(-1)[0])


class Measurements:
    def __init__(self, args, parameter, bodies, *, reference=None, marker_target=None):
        self.args = args
        self.parameter = parameter
        self.bodies = bodies
        self.reference = reference
        self.marker_target = marker_target
        self.last_diagnostics = {}

    def rest(self, b, like):
        x = tensor(b.mesh.x, like)
        if b.shape_indices is not None:
            ids = b.shape_indices.ravel()
            selected = np.flatnonzero(ids >= 0)
            physical = self.parameter.physical_values()
            x = (
                x.flatten()
                .index_copy(
                    0,
                    torch.as_tensor(selected, device=x.device),
                    physical[torch.as_tensor(ids[selected], device=x.device)],
                )
                .reshape(-1, 3)
            )
        return x

    def parts(self, output):
        return output.reshape(self.args.frames, -1, 3)

    def measures(self, b, rest):
        ids = torch.as_tensor(b.mesh.cells, device=rest.device, dtype=torch.long)
        edges = rest[ids[:, 1:]] - rest[ids[:, 0, None]]
        if b.mesh.dim == 3:
            return torch.linalg.det(edges.transpose(1, 2)).abs() / 6
        return torch.linalg.vector_norm(torch.linalg.cross(edges[:, 0], edges[:, 1]), dim=1) / 2

    def selected(self, f):
        tags = f.get("volume_selection", [])
        return [
            b
            for b in self.bodies
            if not b.spec.get("is_obstacle", False) and (not tags or b.tag in tags)
        ]

    def reference_body(self, b):
        return next(pair for pair in self.reference[1] if pair.tag == b.tag)

    def check_states(self, output):
        trace = self.parts(output).detach().numpy()
        minimum = 1.0
        for b in self.bodies:
            ids = b.mesh.cells
            rest = self.rest(b, output).detach().numpy()
            reference = np.stack(
                [rest[ids[:, j]] - rest[ids[:, 0]] for j in range(1, b.mesh.dim + 1)], axis=-1
            )
            for x in trace[:, b.slice]:
                current = np.stack(
                    [x[ids[:, j]] - x[ids[:, 0]] for j in range(1, b.mesh.dim + 1)], axis=-1
                )
                if b.mesh.dim == 3:
                    ratios = np.linalg.det(current) / np.linalg.det(reference)
                else:
                    ratios = (
                        np.cross(current[:, :, 0], current[:, :, 1])[:, 2]
                        / np.cross(reference[:, :, 0], reference[:, :, 1])[:, 2]
                    )
                minimum = min(minimum, float(ratios.min()))
                if not np.isfinite(ratios).all() or np.any(ratios <= 1e-8):
                    raise RejectedTrial("Native rollout contains an inverted or collapsed element")
        self.last_diagnostics["minimum_deformation_jacobian"] = minimum
        if len(trace) > 1:
            size = max(
                np.linalg.norm(np.ptp(np.concatenate([b.mesh.x for b in self.bodies]), axis=0)),
                1e-12,
            )
            self.last_diagnostics["last_frame_relative_motion"] = float(
                np.linalg.norm(trace[-1] - trace[-2], axis=1).max() / size
            )

    def surface(self, b, f, rest):
        facets, labels, _ = b.regions
        tags = f.get("surface_selection", [])
        if isinstance(tags, int):
            tags = [tags]
        if tags:
            facets = facets[np.isin(labels, tags)]
        ids = torch.as_tensor(facets, dtype=torch.long, device=rest.device)
        if b.mesh.dim == 2:
            measure = torch.linalg.vector_norm(rest[ids[:, 1]] - rest[ids[:, 0]], dim=1)
        else:
            measure = (
                torch.linalg.vector_norm(
                    torch.linalg.cross(
                        rest[ids[:, 1]] - rest[ids[:, 0]], rest[ids[:, 2]] - rest[ids[:, 0]]
                    ),
                    dim=1,
                )
                / 2
            )
        return ids, measure

    @staticmethod
    def integrate_error(error, ids, measure):
        e = error[ids]
        n = ids.shape[1]
        return (
            measure
            * (e.square().sum(dim=(1, 2)) + e.sum(dim=1).square().sum(dim=1))
            / (n * (n + 1))
        ).sum()

    def deformation_error(self, f, trace, frame=None):
        weight = loss_weight(f)
        frame = len(trace) - 1 if frame is None else frame
        zero = trace.sum() * 0
        value = zero
        for b in self.selected(f):
            ref = self.reference_body(b)
            error = trace[frame, b.slice] - self.reference[0][frame, ref.slice]
            rest = self.rest(b, trace)
            if f.get("surface_selection"):
                ids, measure = self.surface(b, f, rest)
            else:
                ids = torch.as_tensor(b.mesh.cells, device=trace.device, dtype=torch.long)
                measure = self.measures(b, rest)
            value = value + self.integrate_error(error, ids, measure)
        return weight * value

if __name__ == "__main__":
    raise SystemExit(main())

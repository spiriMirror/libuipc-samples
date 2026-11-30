"""Fit the deformable body's material to its reference surface trajectory."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from uipc import Engine, Logger, Scene, World, builtin, view
from uipc.constitution import (
    ElasticModuli, ElasticModuli2D, FiniteElementExternalForce,
    LinearElasticShell, NeoHookeanShell, StableNeoHookean,
)
from uipc.geometry import label_surface, label_triangle_orient
from uipc.torch import DiffSimModule, DiffSimParameter, DiffSimLR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example_runtime import RejectedTrial
from fem_data import (bounded_logs, initial_guess, lame, load_bodies, Measurements, tensor, time_loss)


def build_case(args, workspace):
    folder = Path(__file__).resolve().parent
    opt = json.loads((folder / "opt.json").read_text(encoding="utf-8"))
    state = json.loads((folder / opt["states"][0]["path"]).read_text(encoding="utf-8"))
    args.planar_thickness = 1e-6
    bodies = load_bodies(folder, state, args.planar_thickness)
    if args.dt is None:
        if "time" in state:
            args.dt = float(state["time"]["dt"])
        else:
            size = np.linalg.norm(np.ptp(np.concatenate([b.mesh.x for b in bodies]), axis=0))
            wave_time = max(
                np.sqrt(float(b.material.get("rho", 1.0)) / float(b.material["E"])) for b in bodies
            )
            args.dt = max(10 * size * wave_time, 0.001)
    if args.frames is None:
        args.frames = 8 if "time" not in state else int(round(float(state["time"]["tend"]) / args.dt))
    args.resistance = float(state.get("solver", {}).get("contact", {}).get("barrier_stiffness", 1e5)) / args.dt**2
    args.newton_tol = 1e-8
    args.adjoint_tol = 1e-14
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

    Logger.set_level(Logger.Level.Warn)
    engine_config = Engine.default_config()
    engine_config["gpu"]["device"] = args.gpu
    engine_config["extras"]["gui"]["enable"] = not args.headless
    engine = Engine("cuda", str(workspace), engine_config)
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

    reference = reference_trajectory(folder, args, opt, workspace)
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

    with torch.no_grad():
        loss_scale = 1 / max(abs(objective()[0].item()), 1e-12)

    def restore(design):
        if not world.recover(0) or world.frame() != 0:
            raise RuntimeError("Could not recover frame 0")
        with torch.no_grad():
            previous = parameters.U().detach().clone()
            parameters.U().copy_(design)
            try:
                parameters.sync()
            except Exception:
                parameters.U().copy_(previous)
                raise

    def optimize_once():
        design = parameters.U().detach().clone()
        optimizer = torch.optim.LBFGS(
            model.parameters(), lr=1.0, max_iter=args.inner_iterations,
            max_eval=max(12, 2 * args.inner_iterations), history_size=10,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-12, tolerance_change=1e-15,
        )
        feasibility = DiffSimLR(model, optimizer)

        def closure():
            optimizer.zero_grad()
            loss, _ = objective()
            loss = loss * loss_scale
            loss.backward()
            return loss

        try:
            optimizer.step(closure)
            with torch.no_grad():
                loss, _ = objective()

        except Exception:
            if world.is_valid():
                restore(design)
                world.retrieve()
            raise
        finally:
            feasibility._hook.remove()
        world.retrieve()
        return loss.item()

    return scene, world, parameters, objective, optimize_once, restore, None


def dof_offset(slot):
    return int(np.asarray(view(slot.geometry().meta().find(builtin.dof_offset))).reshape(-1)[0])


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
    cfg["linear_system"]["fem_preconditioner"] = "mas"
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


def reference_trajectory(folder, args, opt, workspace):
    """Generate a fixed target using the authored reference input."""
    state = json.loads((folder / opt["states"][1]["path"]).read_text(encoding="utf-8"))
    reference_workspace = workspace / "reference"
    reference_workspace.mkdir()
    bodies = load_bodies(folder, state, args.planar_thickness)
    scene = make_fem_scene(args, state, bodies)
    add_bodies(scene, bodies)
    engine_config = Engine.default_config()
    engine_config["gpu"]["device"] = args.gpu
    engine_config["extras"]["gui"]["enable"] = False
    engine = Engine("cuda", str(reference_workspace), engine_config)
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


def show(scene, world, parameters, optimize_once, restore, targets, frames):
    import polyscope as ps
    from polyscope import imgui
    from uipc.gui import SceneGUI

    ps.init()
    ps.set_up_dir("y_up")
    viewer = SceneGUI(scene, surf_type="split")
    viewer.register()
    if targets is not None:
        ps.register_point_cloud("Target", np.asarray(targets).reshape(-1, 3)).set_color((0.9, 0.15, 0.15))
    running = False

    def update():
        nonlocal running
        imgui.TextUnformatted(f"Frame: {world.frame()} / {frames}")
        if imgui.Button("Run / Stop"):
            running = not running
            if running:
                restore(parameters.U().detach())
        if imgui.Button("Reset"):
            running = False
            restore(parameters.U().detach())
            world.retrieve()
            viewer.update()
        if imgui.Button("Optimize"):
            running = False
            print("Loss:", optimize_once())
            viewer.update()
        if running and world.frame() < frames:
            world.advance()
            if not world.is_valid():
                raise RuntimeError(f"Preview failed at frame {world.frame()}")
            world.retrieve()
            viewer.update()
            running = world.frame() < frames

    ps.set_user_callback(update)
    ps.show()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--inner-iterations", type=int, default=3)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--dt", type=float)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    output = Path(__file__).resolve().parents[3] / "output" / "examples" / "backward"
    output.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix="17_kangaroo-", dir=output))
    scene, world, parameters, objective, step, restore, targets = build_case(args, workspace)
    if args.headless:
        with torch.no_grad():
            print("Initial loss:", objective()[0].item())
        for _ in range(args.epochs):
            print("Loss:", step())
    else:
        show(scene, world, parameters, step, restore, targets, args.frames)


if __name__ == "__main__":
    main()

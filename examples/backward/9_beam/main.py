"""Design a beam's free boundary to reduce stress under a volume constraint."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import uipc
from uipc import Engine, Logger, Scene, World, builtin, view
from uipc.constitution import (
    ElasticModuli, ElasticModuli2D, FiniteElementExternalForce,
    LinearElasticShell, NeoHookeanShell, StableNeoHookean,
)
from uipc.geometry import label_surface, label_triangle_orient
from uipc.torch import DiffSimModule, DiffSimParameter, DiffSimLR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example_runtime import RejectedTrial
from fem_data import (initial_guess, lame, load_bodies, loss_weight, Measurements, squared_bound_penalty)


def build_case(args, workspace):
    folder = Path(__file__).resolve().parent
    # The stress gradient subtracts large direct and adjoint terms.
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
    args.adjoint_tol = 1e-20  # Resolve cancellation in the stress gradient.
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

    # Bind the design before World.init reads the scene.
    # Select free boundary coordinates on both the rest and initial meshes.
    excluded = set(opt["variable_to_simulation"][0].get("surface_selection", []))
    initial = []
    for b in bodies:
        if b.spec.get("is_obstacle", False):
            continue
        ids = np.full_like(b.mesh.x, -1, dtype=np.int32)
        boundary = np.unique(b.regions[0])
        banned = set()
        for tag in excluded:
            banned.update(b.regions[2].get(tag, []))
        for vertex in boundary:
            if int(vertex) in banned:
                continue
            for axis in range(b.mesh.dim):
                if not b.masks[vertex, axis]:
                    ids[vertex, axis] = len(initial)
                    initial.append(b.mesh.x[vertex, axis])
        b.shape_indices = ids
    if not initial:
        raise ValueError("No free boundary coordinates selected by this shape problem")
    # A nonnegative entry selects a coordinate in P. Bind the same coordinates
    # on the initial and rest geometries; -1 keeps fixed coordinates unchanged.
    for body in bodies:
        if body.shape_indices is None:
            continue
        for mesh in (body.current, body.rest):
            indices = mesh.vertices().create("diff/position", -np.ones(3, dtype=np.int32))
            view(indices).reshape(-1, 3)[:] = body.shape_indices
    parameters = DiffSimParameter(scene, size=len(initial))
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

    stress, measure_bound, smoothing = opt["functionals"]
    measurements = Measurements(args, parameters, bodies)

    def objective():
        measurements.check_design()
        output = model()
        measurements.check_states(output)
        trace = measurements.parts(output)
        # Combine stress, excess rest measure, and boundary smoothing.
        stress_norm = measurements.stress_norm(stress["objective"], trace)
        stress_loss = loss_weight(stress) * stress_norm.clamp_min(1e-300).pow(stress["power"])
        measure = measurements.rest_measure(measure_bound["objective"], trace)
        measure_loss = squared_bound_penalty(measure_bound, measure)
        smooth_loss = measurements.boundary_smoothing(smoothing, trace)
        loss = trace.sum() * 0 + stress_loss + measure_loss + smooth_loss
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
                measurements.check_design()
                parameters.sync()
            except Exception:
                parameters.U().copy_(previous)
                raise

    def optimize_once():
        design = parameters.U().detach().clone()
        with torch.no_grad():
            before = objective()[0].item()
        # A full step can leave a mesh invalid. Retry from the same design.
        for attempt in range(8):
            restore(design)
            rate = 1.0 * 0.5**attempt
            optimizer = torch.optim.LBFGS(
                model.parameters(), lr=rate, max_iter=1 if attempt else args.inner_iterations,
                max_eval=max(12, 2 * args.inner_iterations), history_size=10,
                line_search_fn=None if attempt else "strong_wolfe",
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

                if loss.item() <= before + 1e-10 * max(1.0, abs(before)):
                    world.retrieve()
                    return loss.item()
                rejection = "The trial increased the loss"
            except (RuntimeError, ValueError, uipc.Exception) as error:
                rejection = str(error).splitlines()[0]
            except Exception:
                if world.is_valid():
                    restore(design)
                    world.retrieve()
                raise
            finally:
                feasibility._hook.remove()
        restore(design)
        world.retrieve()
        raise RuntimeError(f"No acceptable optimization step: {rejection}")

    return scene, world, parameters, objective, optimize_once, restore, None


def dof_offset(slot):
    return int(np.asarray(view(slot.geometry().meta().find(builtin.dof_offset))).reshape(-1)[0])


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
    workspace = Path(tempfile.mkdtemp(prefix="9_beam-", dir=output))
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

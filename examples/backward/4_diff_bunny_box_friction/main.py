"""Fit mesh friction so the bunny reaches the requested horizontal displacement."""

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from uipc import Engine, Logger, Scene, Transform, World, builtin, view
from uipc.geometry import SimplicialComplexIO, label_surface, label_triangle_orient
from uipc.constitution import AffineBodyConstitution
from uipc.torch import DiffSimModule, DiffSimParameter, DiffSimLR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example_runtime import RejectedTrial

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def build_case(args, workspace):
    args.dt = 0.01
    cfg = Scene.default_config()
    cfg["dt"] = args.dt
    cfg["gravity"] = [[0.0], [-9.81], [0.0]]
    cfg["contact"]["enable"] = True
    cfg["contact"]["friction"]["enable"] = True
    cfg["contact"]["d_hat"] = 0.001
    cfg["newton"]["semi_implicit"]["enable"] = 0
    cfg["newton"]["velocity_tol"] = 1e-8
    cfg["newton"]["velocity_tol_relative"] = 0.0
    cfg["linear_system"]["tol_rate"] = 1e-10
    cfg["diff_sim"]["linear_system"]["tol_rate"] = 1e-14
    scene = Scene(cfg)
    scene.contact_tabular().default_model(0.3, 1e9)
    # P[0] controls the friction coefficient used for bunny-support contact.
    scene.contact_tabular().contact_models().create("diff/friction_rate", 0)
    t = Transform.Identity()
    t.translate(np.array([0.0, 0.15, 0.0]))
    t.scale(0.2)
    mesh = SimplicialComplexIO(t).read(str(ASSETS / "sim_data/tetmesh/bunny0.msh"))
    label_surface(mesh)
    label_triangle_orient(mesh)
    AffineBodyConstitution().apply_to(mesh, 1e8)
    velocity = attribute(mesh.instances(), builtin.velocity, np.zeros((4, 4)))
    # Keep the authored initial velocity when --frames changes.
    view(velocity)[0, 0, 3] = 0.5 / (30 * 0.01) * 1.3
    body, _ = scene.objects().create("bunny").geometries().create(mesh)
    t = Transform.Identity()
    t.translate(np.array([0.0, -0.05, 0.0]))
    t.scale(np.array([2.0, 0.1, 2.0]))
    floor = SimplicialComplexIO(t).read(str(ASSETS / "sim_data/trimesh/cube.obj"))
    label_surface(floor)
    AffineBodyConstitution().apply_to(floor, 1e8)
    view(floor.instances().find(builtin.is_fixed))[:] = 1
    scene.objects().create("support").geometries().create(floor)
    parameters = DiffSimParameter(scene, size=1, u2p=lambda u: (torch.sin(u) + 1) / 2)
    with torch.no_grad():
        parameters.U().copy_(torch.as_tensor([-np.pi / 2 + 0.01], dtype=torch.float64).reshape(-1))
        parameters.sync()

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
        return (
            torch.tensor([offset(body)], dtype=torch.int32) if info.frame() == args.frames else None
        )

    model = DiffSimModule(world, end_frame=args.frames, parm=parameters, dof_select=select)

    def objective():
        x = model()
        loss = 1000 * (x - 0.5).square().sum()
        return loss, x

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

    return scene, world, parameters, objective, optimize_once, restore, np.array([[0.5, 0.1, 0.0]])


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


def attribute(collection, name, value):
    found = collection.find(name)
    return found if found is not None else collection.create(name, value)


def offset(slot):
    return int(np.asarray(view(slot.geometry().meta().find(builtin.dof_offset))).reshape(-1)[0])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--inner-iterations", type=int, default=3)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    output = Path(__file__).resolve().parents[3] / "output" / "examples" / "backward"
    output.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix="4_diff_bunny_box_friction-", dir=output))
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

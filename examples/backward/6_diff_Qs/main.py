"""Optimize initial translations of the original two- or three-cube scenes."""

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from uipc import Engine, Logger, Scene, Transform, World, builtin, view
from uipc.geometry import SimplicialComplexIO, label_surface, ground
from uipc.constitution import AffineBodyConstitution
from uipc.torch import DiffSimModule, DiffSimParameter, DiffSimLR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example_runtime import RejectedTrial

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def build_case(args, workspace):
    two = args.variant == "two"
    if args.frames is None:
        args.frames = 500 if two else 300
    if args.inner_iterations is None:
        args.inner_iterations = 3 if two else 10
    args.dt = 0.01 if two else 0.05
    cfg = Scene.default_config()
    cfg["dt"] = args.dt
    cfg["gravity"] = [[0.0], [-10.0], [0.0]]
    cfg["contact"]["enable"] = True
    cfg["contact"]["friction"]["enable"] = False
    cfg["contact"]["d_hat"] = 0.01
    cfg["newton"]["semi_implicit"]["enable"] = 0
    cfg["newton"]["velocity_tol"] = 1e-10 if two else 1e-8
    cfg["newton"]["velocity_tol_relative"] = 0.0
    cfg["linear_system"]["tol_rate"] = 1e-10
    cfg["diff_sim"]["linear_system"]["tol_rate"] = 1e-14
    scene = Scene(cfg)
    scene.contact_tabular().default_model(0.2, 1e9)
    initial = (
        np.array([[0.0, 0.0, 0.0], [0.2, 0.3, 0.0]])
        if two
        else np.array([[0.3, 0.0, 0.0], [0.0, 0.0, 0.0], [-1.2, 3.0, 0.0]])
    )
    axes = [0, 1, 2] if two else [0, 2]
    bodies, centers = [], []
    for i in range(len(initial)):
        transform = Transform.Identity()
        transform.scale(0.23 if two else 1.0)
        asset = "cube2.obj" if i == 0 and not two else "cube.obj"
        mesh = SimplicialComplexIO(transform).read(str(ASSETS / "sim_data/trimesh" / asset))
        label_surface(mesh)
        AffineBodyConstitution().apply_to(mesh, 1e8, 1000.0)
        view(mesh.transforms())[0, :3, 3] = initial[i]
        view(mesh.instances().find(builtin.is_dynamic))[:] = 0
        # Cube i uses the i-th block of P for its selected translation axes.
        ids = -np.ones((4, 4), dtype=np.int32)
        ids[axes, 3] = np.arange(i * len(axes), (i + 1) * len(axes), dtype=np.int32)
        mesh.instances().create("diff/transform", ids)
        vertices = np.asarray(view(mesh.positions())).reshape(-1, 3)
        centers.append((vertices.min(0) + vertices.max(0)) / 2)
        body, _ = scene.objects().create(f"cube{i}").geometries().create(mesh)
        bodies.append(body)
    scene.objects().create("ground").geometries().create(ground(-0.2 if two else -0.6))
    initial_design = initial[:, axes].reshape(-1)
    parameters = DiffSimParameter(scene, size=initial_design.size)
    with torch.no_grad():
        parameters.U().copy_(torch.as_tensor(initial_design, dtype=torch.float64).reshape(-1))
        parameters.sync()
    sample_frames = [args.frames] if two else list(range(10, args.frames + 1, 10)) or [args.frames]
    target = torch.tensor(
        (
            [[0.0, 0.0, 0.0], [0.2, 0.3, 0.0]]
            if two
            else [[0.8, 1.3, 0.0], [0.0, 0.0, 0.0], [0.2, 3.0, 0.0]]
        ),
        dtype=torch.float64,
    )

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
        if info.frame() not in sample_frames:
            return None
        return torch.cat(
            [torch.arange(offset(body), offset(body) + 12, dtype=torch.int32) for body in bodies]
        )

    model = DiffSimModule(world, end_frame=args.frames, parm=parameters, dof_select=select)

    def objective():
        x = model()
        q = x.reshape(len(sample_frames), len(bodies), 12)
        positions = torch.stack(
            [affine_points(q[:, i], np.array([center]))[:, 0] for i, center in enumerate(centers)],
            dim=1,
        )
        mass = 1000 * (0.23**3 if two else 1.0)
        loss = (10 if two else 1) * mass * (positions - target).square().sum()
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

    return scene, world, parameters, objective, optimize_once, restore, target.numpy()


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


def offset(slot):
    return int(np.asarray(view(slot.geometry().meta().find(builtin.dof_offset))).reshape(-1)[0])


def affine_points(q, points):
    """Native libuipc stores q=(translation, row0(A), row1(A), row2(A))."""
    return q[..., :3].unsqueeze(-2) + torch.einsum(
        "...ij,vj->...vi",
        q[..., 3:].reshape(*q.shape[:-1], 3, 3),
        torch.as_tensor(points, dtype=q.dtype, device=q.device),
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--inner-iterations", type=int, default=None)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--variant", choices=("two", "three"), default="three")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    output = Path(__file__).resolve().parents[3] / "output" / "examples" / "backward"
    output.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix="6_diff_Qs-", dir=output))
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

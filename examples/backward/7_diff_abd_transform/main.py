"""Initial-position optimization using the original footprint-containment loss."""

import argparse
from itertools import product
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from uipc import Engine, Logger, Scene, World, builtin, view
from uipc.geometry import SimplicialComplexIO, label_surface, ground
from uipc.constitution import AffineBodyConstitution
from uipc.torch import DiffSimModule, DiffSimParameter, DiffSimLR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example_runtime import RejectedTrial


def build_case(args, workspace):
    args.dt = 0.03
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
    cfg["newton"]["velocity_tol"] = 1e-10
    cfg["newton"]["velocity_tol_relative"] = 0.0
    cfg["linear_system"]["tol_rate"] = 1e-10
    cfg["diff_sim"]["linear_system"]["tol_rate"] = 1e-14
    scene = Scene(cfg)
    scene.contact_tabular().default_model(0.1, 1e9)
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
        corners = torch.stack([affine_points(q[:, i], box) for i, box in enumerate(boxes)], dim=1)
        lower, upper = corners.amin(dim=2)[..., [0, 2]], corners.amax(dim=2)[..., [0, 2]]
        ref_lo, ref_hi = lower[:, reference : reference + 1], upper[:, reference : reference + 1]
        loss = sum(
            torch.relu(term).square().sum()
            for term in (ref_lo - lower, lower - ref_hi, ref_lo - upper, upper - ref_hi)
        )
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
        optimizer = torch.optim.Adamax(model.parameters(), lr=0.01)
        feasibility = DiffSimLR(model, optimizer)

        def closure():
            optimizer.zero_grad()
            loss, _ = objective()
            loss.backward()
            return loss

        try:
            for _ in range(args.inner_iterations):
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
    parser.add_argument("--inner-iterations", type=int, default=10)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--layout", default="cube")
    parser.add_argument("--mesh-dir", type=Path)
    parser.add_argument("--reference-object")
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--offset-frame", type=int, default=0)
    parser.add_argument("--ground", type=float, default=-1.1)
    parser.add_argument("--rho", type=float, default=1000.0)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    output = Path(__file__).resolve().parents[3] / "output" / "examples" / "backward"
    output.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix="7_diff_abd_transform-", dir=output))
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

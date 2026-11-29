"""Optimize initial translations of the original two- or three-cube scenes."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from uipc import Scene, Transform, builtin, view
from uipc.geometry import SimplicialComplexIO, label_surface, ground
from uipc.constitution import AffineBodyConstitution
from example_runtime import Demo, parser, prepare, config, parameter, offset, affine_points, run


def build(args):
    two = args.variant == "two"
    scene = Scene(config(args, friction=False, d_hat=0.01, gravity=-10.0))
    scene.contact_tabular().default_model(0.2, args.resistance)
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
        mesh = SimplicialComplexIO(transform).read(str(args.assets / "sim_data/trimesh" / asset))
        label_surface(mesh)
        AffineBodyConstitution().apply_to(mesh, 1e8, 1000.0)
        view(mesh.transforms())[0, :3, 3] = initial[i]
        view(mesh.instances().find(builtin.is_dynamic))[:] = 0
        ids = -np.ones((4, 4), dtype=np.int32)
        ids[axes, 3] = np.arange(i * len(axes), (i + 1) * len(axes), dtype=np.int32)
        mesh.instances().create("diff/transform", ids)
        vertices = np.asarray(view(mesh.positions())).reshape(-1, 3)
        centers.append((vertices.min(0) + vertices.max(0)) / 2)
        body, _ = scene.objects().create(f"cube{i}").geometries().create(mesh)
        bodies.append(body)
    scene.objects().create("ground").geometries().create(ground(-0.2 if two else -0.6))
    p = parameter(scene, initial[:, axes].reshape(-1))
    sample_frames = [args.frames] if two else list(range(10, args.frames + 1, 10)) or [args.frames]
    target = torch.tensor(
        (
            [[0.0, 0.0, 0.0], [0.2, 0.3, 0.0]]
            if two
            else [[0.8, 1.3, 0.0], [0.0, 0.0, 0.0], [0.2, 3.0, 0.0]]
        ),
        dtype=torch.float64,
    )

    def select(info):
        if info.frame() not in sample_frames:
            return None
        return torch.cat(
            [torch.arange(offset(body), offset(body) + 12, dtype=torch.int32) for body in bodies]
        )

    def loss(x):
        q = x.reshape(len(sample_frames), len(bodies), 12)
        positions = torch.stack(
            [affine_points(q[:, i], np.array([center]))[:, 0] for i, center in enumerate(centers)],
            dim=1,
        )
        mass = 1000 * (0.23**3 if two else 1.0)
        return (10 if two else 1) * mass * (positions - target).square().sum()

    return Demo(
        "6_diff_Qs_" + args.variant,
        args,
        scene,
        p,
        select,
        loss,
        metadata=dict(
            parameter="initial translations",
            axes=axes,
            sample_frames=sample_frames,
            target_centers=target.tolist(),
            quasi_static_predictor=True,
            loss="mass-weighted sampled world-center tracking",
        ),
        targets=target.numpy(),
        slots=bodies,
    )


def main():
    cli = parser(__doc__, frames=None, dt=None, inner=None)
    cli.set_defaults(newton_tol=None, fd_steps=None)
    cli.add_argument("--variant", choices=["two", "three"], default="three")
    args = cli.parse_args()
    two = args.variant == "two"
    if args.frames is None:
        args.frames = 500 if two else 300
    if args.dt is None:
        args.dt = 0.01 if two else 0.05
    if args.inner_iterations is None:
        args.inner_iterations = 3 if two else 10
    if args.newton_tol is None:
        args.newton_tol = 1e-10 if two else 1e-8
    if args.fd_steps is None:
        args.fd_steps = [3e-5, 1e-5] if two else [1e-4, 3e-5]
    args = prepare(args, "6_diff_Qs_" + args.variant)
    return run(build(args))


if __name__ == "__main__":
    raise SystemExit(main())

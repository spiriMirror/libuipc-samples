"""Fit the native discrete-shell bending coefficient to one free corner's height."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from uipc import Scene, builtin, view
from uipc.geometry import trimesh, label_surface
from uipc.constitution import NeoHookeanShell, DiscreteShellBending
from example_runtime import Demo, parser, prepare, config, parameter, offset, run


def build(args):
    scene = Scene(config(args, contact=False))
    mesh = trimesh(
        np.array([[-0.5, 0.0, 0.5], [0.5, 0.0, 0.5], [0.5, 0.0, -0.5], [-0.5, 0.0, -0.5]]),
        np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
    )
    label_surface(mesh)
    NeoHookeanShell().apply_to(mesh)
    if args.initial_kappa <= 0:
        raise ValueError("initial-kappa must be positive")
    # The selected attribute is raw kappa, not Young's modulus. The old script
    # overwrote it with 1500 after init despite naming the value 'E'.
    DiscreteShellBending().apply_to(mesh, float(args.initial_kappa))
    view(mesh.vertices().find(builtin.is_fixed)).reshape(-1)[:] = [1, 1, 1, 0]
    mesh.edges().create("diff/bending_stiffness", 0)
    body, _ = scene.objects().create("cloth").geometries().create(mesh)
    p = parameter(scene, [np.sqrt(args.initial_kappa)], lambda u: u.square())

    def select(info):
        return (
            torch.tensor([offset(body) + 10], dtype=torch.int32)
            if info.frame() == args.frames
            else None
        )

    return Demo(
        "5_diff_discrete_shell_bending",
        args,
        scene,
        p,
        select,
        lambda y: 1000 * (y + 0.3).square().sum(),
        metadata=dict(
            parameter="raw Discrete Shells bending kappa",
            initial_kappa=args.initial_kappa,
            target_y=-0.3,
            loss="1000 * squared free-corner height error",
        ),
    )


def main():
    cli = parser(__doc__, frames=30)
    cli.add_argument("--initial-kappa", type=float, default=1500.0)
    args = prepare(cli.parse_args(), "5_diff_discrete_shell_bending")
    return run(build(args))


if __name__ == "__main__":
    raise SystemExit(main())

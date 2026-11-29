"""Optimize the first bunny's initial velocity to move the second bunny."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from uipc import Scene, Transform, builtin, view
from uipc.geometry import SimplicialComplexIO, label_surface, label_triangle_orient, ground
from uipc.constitution import AffineBodyConstitution
from example_runtime import (
    Demo,
    parser,
    prepare,
    config,
    parameter,
    attribute,
    offset,
    tet_volume,
    run,
)


def build(args):
    scene = Scene(config(args, friction=False, d_hat=0.01, gravity=-10.0))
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
    ids = -np.ones((4, 4), dtype=np.int32)
    ids[0, 3], ids[2, 3] = 0, 1
    first.instances().create("diff/velocity", ids)
    scene.objects().create("striker").geometries().create(first)
    second = mesh.copy()
    view(second.transforms())[0, 0, 3] = 1.0
    body, _ = scene.objects().create("receiver").geometries().create(second)
    scene.objects().create("ground").geometries().create(ground(-0.2))
    p = parameter(scene, [4.0, 0.0])
    target = torch.tensor([2.0, 0.0, 0.0], dtype=torch.float64)

    def select(info):
        return (
            torch.arange(offset(body), offset(body) + 3, dtype=torch.int32)
            if info.frame() == args.frames
            else None
        )

    return Demo(
        "1_diff_bunny_bump",
        args,
        scene,
        p,
        select,
        lambda x: 10 * mass * (x - target).square().sum(),
        metadata=dict(
            parameter="initial velocity x/z",
            target_translation=target.tolist(),
            loss="10 * receiver_mass * squared translation error",
        ),
        targets=np.array([[2.0, 0.0, 0.0]]),
        slots=[body],
    )


def main():
    args = prepare(parser(__doc__, frames=25, inner=3).parse_args(), "1_diff_bunny_bump")
    return run(build(args))


if __name__ == "__main__":
    raise SystemExit(main())

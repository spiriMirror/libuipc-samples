"""Fit ground friction to the sliding bunny's terminal translation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from uipc import Scene, Transform, builtin, view
from uipc.geometry import SimplicialComplexIO, label_surface, label_triangle_orient, ground
from uipc.constitution import AffineBodyConstitution
from example_runtime import Demo, parser, prepare, config, parameter, attribute, offset, run


def build(args):
    scene = Scene(config(args))
    scene.contact_tabular().default_model(0.3, args.resistance)
    scene.contact_tabular().contact_models().create("diff/friction_rate", 0)
    t = Transform.Identity()
    t.translate(np.array([0.0, 0.15, 0.0]))
    t.scale(0.2)
    mesh = SimplicialComplexIO(t).read(str(args.assets / "sim_data/tetmesh/bunny0.msh"))
    label_surface(mesh)
    label_triangle_orient(mesh)
    AffineBodyConstitution().apply_to(mesh, 1e8)
    velocity = attribute(mesh.instances(), builtin.velocity, np.zeros((4, 4)))
    view(velocity)[0, 0, 3] = 2.0
    body, _ = scene.objects().create("bunny").geometries().create(mesh)
    scene.objects().create("ground").geometries().create(ground())
    p = parameter(scene, [-np.pi / 2 + 0.01], lambda u: (torch.sin(u) + 1) / 2)
    target = torch.tensor([0.3, 0.0, 0.0], dtype=torch.float64)

    def select(info):
        return (
            torch.arange(offset(body), offset(body) + 3, dtype=torch.int32)
            if info.frame() == args.frames
            else None
        )

    return Demo(
        "3_diff_bunny_ground_friction",
        args,
        scene,
        p,
        select,
        lambda x: 1000 * (x - target).square().sum(),
        metadata=dict(
            parameter="one ground friction coefficient",
            target_translation=target.tolist(),
            loss="1000 * squared translation error",
        ),
        targets=np.array([[0.3, 0.0, 0.0]]),
        slots=[body],
    )


def main():
    args = prepare(parser(__doc__, frames=20).parse_args(), "3_diff_bunny_ground_friction")
    return run(build(args))


if __name__ == "__main__":
    raise SystemExit(main())

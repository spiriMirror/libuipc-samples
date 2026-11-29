"""Fit mesh friction so the bunny reaches the requested horizontal displacement."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from uipc import Scene, Transform, builtin, view
from uipc.geometry import SimplicialComplexIO, label_surface, label_triangle_orient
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
    # Keep the authored initial velocity when --frames changes.
    view(velocity)[0, 0, 3] = 0.5 / (30 * 0.01) * 1.3
    body, _ = scene.objects().create("bunny").geometries().create(mesh)
    t = Transform.Identity()
    t.translate(np.array([0.0, -0.05, 0.0]))
    t.scale(np.array([2.0, 0.1, 2.0]))
    floor = SimplicialComplexIO(t).read(str(args.assets / "sim_data/trimesh/cube.obj"))
    label_surface(floor)
    AffineBodyConstitution().apply_to(floor, 1e8)
    view(floor.instances().find(builtin.is_fixed))[:] = 1
    scene.objects().create("support").geometries().create(floor)
    p = parameter(scene, [-np.pi / 2 + 0.01], lambda u: (torch.sin(u) + 1) / 2)

    def select(info):
        return (
            torch.tensor([offset(body)], dtype=torch.int32) if info.frame() == args.frames else None
        )

    return Demo(
        "4_diff_bunny_box_friction",
        args,
        scene,
        p,
        select,
        lambda x: 1000 * (x - 0.5).square().sum(),
        metadata=dict(
            parameter="one mesh friction coefficient",
            target_translation_x=0.5,
            loss="1000 * squared horizontal translation error",
        ),
        targets=np.array([[0.5, 0.1, 0.0]]),
        slots=[body],
    )


def main():
    args = prepare(parser(__doc__, frames=30, inner=3).parse_args(), "4_diff_bunny_box_friction")
    return run(build(args))


if __name__ == "__main__":
    raise SystemExit(main())

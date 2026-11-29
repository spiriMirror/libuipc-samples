"""Fit the membrane shear coefficient to the middle vertices' target height."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from uipc import Scene, builtin, view
from uipc.geometry import SimplicialComplexIO, label_surface
from uipc.constitution import NeoHookeanShell, ElasticModuli2D
from example_runtime import Demo, parser, prepare, config, parameter, offset, run


def build(args):
    scene = Scene(config(args, contact=False))
    mesh = SimplicialComplexIO().read(str(args.assets / "sim_data/trimesh/grid10x10.obj"))
    label_surface(mesh)
    moduli = ElasticModuli2D.youngs_poisson(1e5, 0.49)
    NeoHookeanShell().apply_to(mesh, moduli, mass_density=200.0, thickness=0.001)
    positions = np.asarray(view(mesh.positions())).reshape(-1, 3)
    view(mesh.vertices().find(builtin.is_fixed)).reshape(-1)[:] = np.abs(positions[:, 0]) > 0.49
    middle = np.flatnonzero(np.abs(positions[:, 0]) < 0.1)
    if middle.size == 0:
        raise ValueError("The cloth asset has no middle vertices")
    mesh.triangles().create("diff/mu", 0)
    body, _ = scene.objects().create("cloth").geometries().create(mesh)
    p = parameter(scene, [np.sqrt(moduli.mu() / 1e5)], lambda u: 1e5 * u.square())

    def select(info):
        return (
            torch.tensor(offset(body) + 3 * middle + 1, dtype=torch.int32)
            if info.frame() == args.frames
            else None
        )

    return Demo(
        "2_diff_neo_hookean_shell",
        args,
        scene,
        p,
        select,
        lambda y: 1000 * (y + 0.2).square().sum(),
        metadata=dict(
            parameter="native NH-shell mu, lambda fixed",
            target_y=-0.2,
            initial_mu=moduli.mu(),
            loss="1000 * sum of middle-vertex squared height errors",
        ),
    )


def main():
    args = prepare(parser(__doc__, frames=20).parse_args(), "2_diff_neo_hookean_shell")
    return run(build(args))


if __name__ == "__main__":
    raise SystemExit(main())

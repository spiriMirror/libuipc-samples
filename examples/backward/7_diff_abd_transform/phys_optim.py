"""Initial-position optimization using the original footprint-containment loss."""

from pathlib import Path
from itertools import product
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from uipc import Scene, builtin, view
from uipc.geometry import SimplicialComplexIO, label_surface, ground
from uipc.constitution import AffineBodyConstitution
from example_runtime import Demo, prepare, config, parameter, offset, affine_points, run


def build(args):
    if args.sample_every <= 0 or not (0 <= args.offset_frame < args.frames):
        raise ValueError("Invalid sampling interval or offset frame")
    folder = (
        args.mesh_dir or Path(__file__).resolve().parent / "data/layer_layout" / args.layout
    ).resolve()
    paths = sorted(folder.glob("*.obj"))
    if not paths:
        raise FileNotFoundError(f"No OBJ layout meshes found in {folder}")
    scene = Scene(config(args))
    scene.contact_tabular().default_model(0.1, args.resistance)
    bodies, boxes, names, bounds = [], [], [], []
    for i, path in enumerate(paths):
        mesh = SimplicialComplexIO().read(str(path))
        label_surface(mesh)
        AffineBodyConstitution().apply_to(mesh, 1e8, args.rho)
        view(mesh.instances().find(builtin.is_dynamic))[:] = 0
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
    p = parameter(scene, np.zeros(2 * len(bodies)))
    sample_frames = list(
        range(args.offset_frame + args.sample_every, args.frames + 1, args.sample_every)
    ) or [args.frames]

    def select(info):
        if info.frame() not in sample_frames:
            return None
        return torch.cat(
            [torch.arange(offset(body), offset(body) + 12, dtype=torch.int32) for body in bodies]
        )

    def loss(x):
        q = x.reshape(len(sample_frames), len(bodies), 12)
        corners = torch.stack([affine_points(q[:, i], box) for i, box in enumerate(boxes)], dim=1)
        lower, upper = corners.amin(dim=2)[..., [0, 2]], corners.amax(dim=2)[..., [0, 2]]
        ref_lo, ref_hi = lower[:, reference : reference + 1], upper[:, reference : reference + 1]
        return sum(
            torch.relu(term).square().sum()
            for term in (ref_lo - lower, lower - ref_hi, ref_lo - upper, upper - ref_hi)
        )

    return Demo(
        "7_diff_abd_transform",
        args,
        scene,
        p,
        select,
        loss,
        metadata=dict(
            parameter="initial x/z translations",
            layout=args.layout,
            mesh_directory=str(folder),
            objects=names,
            reference_object=names[reference],
            sample_frames=sample_frames,
            quasi_static_predictor=True,
            loss="sampled x/z AABB containment relative to the reference object",
        ),
        optimizer_kind="adamax",
        slots=bodies,
    )


class PhysOptim:
    """Compatibility wrapper; construction no longer opens a blocking GUI."""

    def __init__(self, args):
        self.demo = build(prepare(args, "7_diff_abd_transform"))

    def run(self):
        return run(self.demo)


if __name__ == "__main__":
    from config import parse_options

    args, _ = parse_options()
    raise SystemExit(PhysOptim(args).run())

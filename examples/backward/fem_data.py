"""FEM mesh data and measurements used by the imported comparison examples.

This module reads authored inputs and computes reusable geometry integrals. It
does not create a scene, bind differentiation attributes, or run a solver.
"""

import builtins
from dataclasses import dataclass

import numpy as np
import torch

from example_runtime import RejectedTrial
from native_mesh import boundary_conditions, embed_points, expression, read_mesh, transformed


@dataclass
class Body:
    mesh: object
    spec: dict
    material: dict
    masks: np.ndarray
    target: np.ndarray
    forces: np.ndarray
    regions: tuple
    tag: int
    scale: float
    current: object = None
    rest: object = None
    slot: object = None
    physical_lambda: np.ndarray | None = None
    physical_mu: np.ndarray | None = None
    shape_indices: np.ndarray | None = None
    slice: builtins.slice | None = None


def lame(material, dim):
    E, nu = float(material["E"]), float(material["nu"])
    mu = E / (2 * (1 + nu))
    lam = E * nu / (1 - nu * nu) if dim == 2 else E * nu / ((1 + nu) * (1 - 2 * nu))
    return lam, mu


def tensor(value, like=None):
    return torch.as_tensor(
        value, dtype=torch.float64, device=like.device if like is not None else None
    )


def material_for(spec, tag):
    value = spec["materials"]
    if isinstance(value, list):
        return next(v for v in value if v["id"] == tag)
    return value


def load_bodies(folder, state, thickness):
    bodies = []
    for i, g in enumerate(state["geometry"]):
        if not g.get("enabled", True):
            continue
        mesh = transformed(read_mesh(folder / g["mesh"]), g)
        masks, target, force, regions = boundary_conditions(
            mesh, g, state.get("boundary_conditions", {})
        )
        tag = int(g.get("volume_selection", i + 1))
        if mesh.dim == 2 and np.ptp(mesh.x[:, 2]) > 1e-10:
            raise ValueError("Planar baseline meshes must lie in an XY plane")
        bodies.append(
            Body(
                mesh,
                g,
                material_for(state, tag),
                masks,
                target,
                force,
                regions,
                tag,
                thickness if mesh.dim == 2 else 1.0,
            )
        )
    return bodies


def initial_guess(body):
    rest = body.mesh.x
    result = rest.copy()
    for axis in range(3):
        ids = np.flatnonzero(body.masks[:, axis])
        if len(ids) and np.any(body.target[ids, axis] != rest[ids, axis]):
            A = np.column_stack([np.ones(len(rest)), rest])
            coefficient = np.linalg.lstsq(
                A[ids], body.target[ids, axis] - rest[ids, axis], rcond=None
            )[0]
            result[:, axis] += A @ coefficient
            result[ids, axis] = body.target[ids, axis]
    return result


def bounded_logs(initial, limits):
    initial = np.asarray(initial, dtype=float)
    if limits is None:
        return initial, lambda u: u
    lo, hi = map(float, limits)
    fraction = (initial - lo) / (hi - lo)
    if np.any(fraction <= 0) or np.any(fraction >= 1):
        raise ValueError("Initial material must lie strictly inside the declared log bounds")
    return np.log(fraction / (1 - fraction)), lambda u: lo + (hi - lo) * torch.sigmoid(u)


def read_marker_target(folder, bodies, form):
    data = np.loadtxt(folder / form["target_data_path"])
    material = next(b for b in bodies if not b.spec.get("is_obstacle", False))
    ids, weights = embed_points(material.mesh, data[:, :3], form.get("tolerance", 1e-7))
    return material, ids, weights, data[:, 3:]


def loss_weight(spec):
    return float(spec.get("weight", 1.0))


def time_loss(spec, frame_count, dt, at_frame):
    """A terminal measurement or a time integral, as prescribed by the input."""
    if spec.get("integral_type", "uniform") == "final":
        value = at_frame(frame_count - 1)
    else:
        value = dt * torch.stack([at_frame(t) for t in range(frame_count)]).sum()
    return loss_weight(spec) * value


def squared_bound_penalty(spec, value):
    lo, hi = spec["soft_bound"]
    return loss_weight(spec) * (torch.relu(lo - value).square() + torch.relu(value - hi).square())


class Measurements:
    def __init__(self, args, parameter, bodies, *, reference=None, marker_target=None):
        self.args = args
        self.parameter = parameter
        self.bodies = bodies
        self.reference = reference
        self.marker_target = marker_target

    def rest(self, b, like):
        x = tensor(b.mesh.x, like)
        if b.shape_indices is not None:
            ids = b.shape_indices.ravel()
            selected = np.flatnonzero(ids >= 0)
            physical = self.parameter.physical_values()
            x = (
                x.flatten()
                .index_copy(
                    0,
                    torch.as_tensor(selected, device=x.device),
                    physical[torch.as_tensor(ids[selected], device=x.device)],
                )
                .reshape(-1, 3)
            )
        return x

    def parts(self, output):
        return output.reshape(self.args.frames, -1, 3)

    def measures(self, b, rest):
        ids = torch.as_tensor(b.mesh.cells, device=rest.device, dtype=torch.long)
        edges = rest[ids[:, 1:]] - rest[ids[:, 0, None]]
        if b.mesh.dim == 3:
            return torch.linalg.det(edges.transpose(1, 2)).abs() / 6
        return torch.linalg.vector_norm(torch.linalg.cross(edges[:, 0], edges[:, 1]), dim=1) / 2

    def selected(self, f):
        tags = f.get("volume_selection", [])
        return [
            b
            for b in self.bodies
            if not b.spec.get("is_obstacle", False) and (not tags or b.tag in tags)
        ]

    def center(self, b, x, rest):
        ids = torch.as_tensor(b.mesh.cells, device=x.device, dtype=torch.long)
        weights = self.measures(b, rest)
        return (x[ids].mean(dim=1) * weights[:, None]).sum(dim=0) / weights.sum()

    def reference_body(self, b):
        return next(pair for pair in self.reference[1] if pair.tag == b.tag)

    def check_design(self):
        with torch.no_grad():
            for b in self.bodies:
                if b.shape_indices is None:
                    continue
                x = self.rest(b, self.parameter.U()).numpy()
                ids = b.mesh.cells
                if b.mesh.dim == 2:
                    cross = np.cross(x[ids[:, 1]] - x[ids[:, 0]], x[ids[:, 2]] - x[ids[:, 0]])[:, 2]
                    original = np.cross(
                        b.mesh.x[ids[:, 1]] - b.mesh.x[ids[:, 0]],
                        b.mesh.x[ids[:, 2]] - b.mesh.x[ids[:, 0]],
                    )[:, 2]
                    if np.any(cross / original <= 1e-6):
                        raise ValueError("Designed planar triangle would invert or collapse")

    def check_states(self, output):
        trace = self.parts(output).detach().numpy()
        for b in self.bodies:
            ids = b.mesh.cells
            rest = self.rest(b, output).detach().numpy()
            reference = np.stack(
                [rest[ids[:, j]] - rest[ids[:, 0]] for j in range(1, b.mesh.dim + 1)], axis=-1
            )
            for x in trace[:, b.slice]:
                current = np.stack(
                    [x[ids[:, j]] - x[ids[:, 0]] for j in range(1, b.mesh.dim + 1)], axis=-1
                )
                if b.mesh.dim == 3:
                    ratios = np.linalg.det(current) / np.linalg.det(reference)
                else:
                    ratios = (
                        np.cross(current[:, :, 0], current[:, :, 1])[:, 2]
                        / np.cross(reference[:, :, 0], reference[:, :, 1])[:, 2]
                    )
                if not np.isfinite(ratios).all() or np.any(ratios <= 1e-8):
                    raise RejectedTrial("Native rollout contains an inverted or collapsed element")

    def surface(self, b, f, rest):
        facets, labels, _ = b.regions
        tags = f.get("surface_selection", [])
        if isinstance(tags, int):
            tags = [tags]
        if tags:
            facets = facets[np.isin(labels, tags)]
        ids = torch.as_tensor(facets, dtype=torch.long, device=rest.device)
        if b.mesh.dim == 2:
            measure = torch.linalg.vector_norm(rest[ids[:, 1]] - rest[ids[:, 0]], dim=1)
        else:
            measure = (
                torch.linalg.vector_norm(
                    torch.linalg.cross(
                        rest[ids[:, 1]] - rest[ids[:, 0]], rest[ids[:, 2]] - rest[ids[:, 0]]
                    ),
                    dim=1,
                )
                / 2
            )
        return ids, measure

    @staticmethod
    def integrate_error(error, ids, measure):
        e = error[ids]
        n = ids.shape[1]
        return (
            measure
            * (e.square().sum(dim=(1, 2)) + e.sum(dim=1).square().sum(dim=1))
            / (n * (n + 1))
        ).sum()

    def stress(self, b, x, rest):
        ids = torch.as_tensor(b.mesh.cells, dtype=torch.long, device=x.device)
        E = (rest[ids[:, 1:]] - rest[ids[:, 0, None]]).transpose(1, 2)
        D = (x[ids[:, 1:]] - x[ids[:, 0, None]]).transpose(1, 2)
        lam, mu = lame(b.material, b.mesh.dim)
        if b.physical_lambda is not None:
            physical = self.parameter.physical_values()
            lam = physical[torch.as_tensor(b.physical_lambda, device=x.device)]
            mu = physical[torch.as_tensor(b.physical_mu, device=x.device)]
        else:
            lam = tensor(np.full(len(ids), lam + mu if b.mesh.dim == 3 else lam), x)
            mu = tensor(np.full(len(ids), mu), x)
        if b.mesh.dim == 3:
            F = D @ torch.linalg.inv(E)
            J = torch.linalg.det(F)
            cof = torch.stack(
                [
                    torch.linalg.cross(F[:, :, 1], F[:, :, 2]),
                    torch.linalg.cross(F[:, :, 2], F[:, :, 0]),
                    torch.linalg.cross(F[:, :, 0], F[:, :, 1]),
                ],
                dim=2,
            )
            return mu[:, None, None] * F + (lam * (J - 1) - mu)[:, None, None] * cof
        W = torch.linalg.inv(E.transpose(1, 2) @ E)
        if b.material["type"] == "LinearElasticity":
            ED = E.transpose(1, 2) @ D
            S = 0.5 * (ED + ED.transpose(1, 2)) - E.transpose(1, 2) @ E
            WS = W @ S
            tr = WS.diagonal(dim1=1, dim2=2).sum(1)
            A = lam[:, None, None] * tr[:, None, None] * W + 2 * mu[:, None, None] * (WS @ W)
            return E @ A @ E.transpose(1, 2)
        G = D.transpose(1, 2) @ D
        logJ = 0.5 * torch.log(torch.linalg.det(G) * torch.linalg.det(W))
        P = mu[:, None, None] * (D @ W) + (lam * logJ - mu)[:, None, None] * (
            D @ torch.linalg.inv(G)
        )
        return P @ E.transpose(1, 2)

    def rest_measure(self, f, trace):
        weight = loss_weight(f)
        zero = trace.sum() * 0
        return weight * sum(
            (self.measures(b, self.rest(b, trace)).sum() for b in self.selected(f)), zero
        )

    def integrated_position(self, f, trace, frame=None):
        weight = loss_weight(f)
        frame = len(trace) - 1 if frame is None else frame
        zero = trace.sum() * 0
        value = zero
        for b in self.selected(f):
            rest = self.rest(b, trace)
            ids = torch.as_tensor(b.mesh.cells, device=trace.device, dtype=torch.long)
            value = (
                value
                + (
                    self.measures(b, rest) * trace[frame, b.slice][ids].mean(dim=1)[:, f["dim"]]
                ).sum()
            )
        return weight * value

    def center_error(self, f, trace, frame=None):
        weight = loss_weight(f)
        frame = len(trace) - 1 if frame is None else frame
        zero = trace.sum() * 0
        value = zero
        for b in self.selected(f):
            ref = self.reference_body(b)
            a = self.center(b, trace[frame, b.slice], self.rest(b, trace))
            target = self.center(
                ref, self.reference[0][frame, ref.slice], tensor(ref.mesh.x, trace)
            )
            value = value + (a - target).square().sum()
        return weight * value

    def marker_error(self, f, trace, frame=None):
        weight = loss_weight(f)
        frame = len(trace) - 1 if frame is None else frame
        b, ids, w, target = self.marker_target
        positions = (
            trace[frame, b.slice][torch.as_tensor(ids, device=trace.device)]
            * tensor(w, trace)[..., None]
        ).sum(1)
        return weight * (positions - tensor(target, trace)).square().sum()

    def deformation_error(self, f, trace, frame=None):
        weight = loss_weight(f)
        frame = len(trace) - 1 if frame is None else frame
        zero = trace.sum() * 0
        value = zero
        for b in self.selected(f):
            ref = self.reference_body(b)
            error = trace[frame, b.slice] - self.reference[0][frame, ref.slice]
            rest = self.rest(b, trace)
            if f.get("surface_selection"):
                ids, measure = self.surface(b, f, rest)
            else:
                ids = torch.as_tensor(b.mesh.cells, device=trace.device, dtype=torch.long)
                measure = self.measures(b, rest)
            value = value + self.integrate_error(error, ids, measure)
        return weight * value

    def boundary_function_error(self, f, trace, frame=None):
        weight = loss_weight(f)
        frame = len(trace) - 1 if frame is None else frame
        zero = trace.sum() * 0
        value = zero
        for b in self.selected(f):
            ids, measure = self.surface(b, f, self.rest(b, trace))
            if b.mesh.dim != 2:
                raise ValueError("This function-target port expects planar boundary edges")
            for s, w in (
                (0.1127016653792583, 5 / 18),
                (0.5, 4 / 9),
                (0.8872983346207417, 5 / 18),
            ):
                points = (1 - s) * trace[frame, b.slice][ids[:, 0]] + s * trace[frame, b.slice][
                    ids[:, 1]
                ]
                value = value + (measure * w * expression(f["target_function"], points)).sum()
        return weight * value

    def stress_norm(self, f, trace, frame=None):
        weight = loss_weight(f)
        frame = len(trace) - 1 if frame is None else frame
        zero = trace.sum() * 0
        value = zero
        for b in self.selected(f):
            rest = self.rest(b, trace)
            norm2 = self.stress(b, trace[frame, b.slice], rest).square().sum(dim=(1, 2))
            value = value + (self.measures(b, rest) * norm2.pow(f.get("power", 2) / 2)).sum()
        return weight * value

    def boundary_smoothing(self, f, trace):
        weight = loss_weight(f)
        zero = trace.sum() * 0
        value = zero
        for b in self.selected(f):
            rest = self.rest(b, trace)
            ids, _ = self.surface(b, f, rest)
            if not ids.numel():
                continue
            edges = set()
            for face in ids.cpu().numpy():
                for i in range(len(face)):
                    for j in range(i + 1, len(face)):
                        edges.add(tuple(sorted((int(face[i]), int(face[j])))))
            pairs = np.array(sorted(edges), dtype=np.int64)
            rows = torch.as_tensor(np.r_[pairs[:, 0], pairs[:, 1]], device=trace.device)
            cols = torch.as_tensor(np.r_[pairs[:, 1], pairs[:, 0]], device=trace.device)
            count = torch.zeros(len(rest), dtype=rest.dtype, device=rest.device).index_add(
                0, rows, torch.ones(len(rows), dtype=rest.dtype, device=rest.device)
            )
            total = torch.zeros_like(rest).index_add(0, rows, rest[cols])
            active = count > 0
            lap = rest[active] - total[active] / count[active, None]
            # The input requests the power of the unnormalized graph residual.
            value = value + lap.square().sum(1).pow(f.get("power", 2) / 2).sum()
        return weight * value

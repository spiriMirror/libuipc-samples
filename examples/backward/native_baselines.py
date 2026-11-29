"""Native libuipc-diff ports of the bundled DiffIPC input files.

The original inputs remain unchanged. Runtime metadata records native material,
discretization and static-relaxation choices instead of claiming CPU equivalence.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import copy
import json
import numpy as np
import torch
from uipc import Scene, Engine, World, builtin, view
from uipc.constitution import (
    StableNeoHookean,
    NeoHookeanShell,
    LinearElasticShell,
    ElasticModuli,
    ElasticModuli2D,
    FiniteElementExternalForce,
)
from uipc.geometry import label_surface, label_triangle_orient
from example_runtime import Demo, RejectedTrial, parser, prepare, config, parameter, offset, run
from native_mesh import read_mesh, transformed, boundary_conditions, embed_points, expression

MODES = {
    "8_bunnies": "velocity",
    "11_puzzle_piece": "velocity",
    "12_tentacles": "velocity",
    "13_sine_bar": "field",
    "14_material_bridge": "field",
    "15_static_cube": "lame",
    "16_static_microstructure": "young_poisson",
    "17_kangaroo": "body_lame",
    "18_friction_bunny": "friction",
    "19_bounce_ball": "field",
    "9_beam": "shape",
    "10_hook": "shape",
}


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
    slice: slice | None = None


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


def initial_guess(body, case):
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


def bind_parameters(scene, bodies, opt, state, case, reference):
    mode = MODES[case]
    if reference:
        return None, dict(mode="constant reference")
    if mode == "velocity":
        tag = 2 if case == "8_bunnies" else 1
        body = next(b for b in bodies if b.tag == tag)
        dim = body.mesh.dim
        raw = opt["parameters"][0]["initial"]
        initial = raw[-dim:] if case == "11_puzzle_piece" else raw[:dim]
        ids = np.full(3, -1, dtype=np.int32)
        ids[:dim] = np.arange(dim)
        body.current.vertices().create("diff/velocity", ids)
        return parameter(scene, initial), dict(
            mode="initial velocity", body=tag, axes=list("xyz"[:dim])
        )
    if mode == "friction":
        value = float(opt["parameters"][0]["initial"][0])
        scene.contact_tabular().contact_models().create("diff/friction_rate", 0)
        return parameter(scene, [np.sqrt(value)], lambda u: u.square()), dict(
            mode="friction", map="mu=u^2"
        )
    if mode == "shape":
        excluded = set(opt["variable_to_simulation"][0].get("surface_selection", []))
        initial = []
        for b in bodies:
            if b.spec.get("is_obstacle", False):
                continue
            ids = np.full_like(b.mesh.x, -1, dtype=np.int32)
            boundary = np.unique(b.regions[0])
            banned = set()
            for tag in excluded:
                banned.update(b.regions[2].get(tag, []))
            for vertex in boundary:
                if int(vertex) in banned:
                    continue
                for axis in range(b.mesh.dim):
                    if not b.masks[vertex, axis]:
                        ids[vertex, axis] = len(initial)
                        initial.append(b.mesh.x[vertex, axis])
            b.shape_indices = ids
            for mesh in (b.current, b.rest):
                attr = mesh.vertices().create("diff/position", -np.ones(3, dtype=np.int32))
                view(attr).reshape(-1, 3)[:] = ids
        if not initial:
            raise ValueError("No free boundary coordinates selected by this shape problem")
        return parameter(scene, initial), dict(
            mode="boundary rest and initial shape", count=len(initial)
        )

    selected = [b for b in bodies if not b.spec.get("is_obstacle", False) and not b.masks.all()]
    if mode == "young_poisson":
        body = next(b for b in selected if b.tag == 10)
        logE, nu = opt["parameters"][0]["initial"]
        lower, upper = -0.999, 0.499999
        fraction = (nu - lower) / (upper - lower)

        def mapping(u):
            young = torch.exp(u[0])
            poisson = lower + (upper - lower) * torch.sigmoid(u[1])
            mu = young / (2 * (1 + poisson))
            lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
            return torch.stack([lam + mu, mu])

        collection = body.current.tetrahedra()
        collection.create("diff/lambda", 0)
        collection.create("diff/mu", 1)
        body.physical_lambda = np.zeros(len(body.mesh.cells), dtype=np.int64)
        body.physical_mu = np.ones(len(body.mesh.cells), dtype=np.int64)
        return parameter(scene, [logE, np.log(fraction / (1 - fraction))], mapping), dict(
            mode="Young's modulus and Poisson ratio", body=10, poisson_interval=[lower, upper]
        )

    per_element = mode == "field"
    counts = [len(b.mesh.cells) if per_element else 1 for b in selected]
    total = sum(counts)
    initial_lambda, initial_mu = [], []
    cursor = 0
    shifted = np.zeros(total, dtype=np.float64)
    for body, count in zip(selected, counts):
        lam, mu = lame(body.material, body.mesh.dim)
        initial_lambda.extend([np.log(lam)] * count)
        initial_mu.extend([np.log(mu)] * count)
        indices = np.arange(cursor, cursor + count, dtype=np.int32)
        if not per_element:
            indices = np.repeat(indices, len(body.mesh.cells))
        collection = body.current.tetrahedra() if body.mesh.dim == 3 else body.current.triangles()
        a = collection.create("diff/lambda", -1)
        z = collection.create("diff/mu", -1)
        view(a).reshape(-1)[:] = indices
        view(z).reshape(-1)[:] = indices + total
        body.physical_lambda = indices.astype(np.int64)
        body.physical_mu = (indices + total).astype(np.int64)
        shifted[cursor : cursor + count] = int(body.mesh.dim == 3)
        cursor += count
    raw = opt["parameters"][0].get("initial")
    if raw is not None:
        if mode == "body_lame" and len(raw) == 2 * len(bodies):
            chosen = [next(i for i, other in enumerate(bodies) if other is b) for b in selected]
            initial_lambda = [raw[i] for i in chosen]
            initial_mu = [raw[len(bodies) + i] for i in chosen]
        elif len(raw) == 2 * total:
            initial_lambda, initial_mu = raw[:total], raw[total:]
        else:
            raise ValueError("Unexpected initial material parameter layout")
    bounds = opt.get("solver", {}).get("nonlinear", {}).get("box_constraints", {}).get("bounds")
    if bounds is not None and (len(bounds) != 2 or isinstance(bounds[0], list)):
        bounds = None
    initial, log_map = bounded_logs(initial_lambda + initial_mu, bounds)

    def mapping(u):
        values = torch.exp(log_map(u))
        return torch.cat(
            [values[:total] + tensor(shifted, values) * values[total:], values[total:]]
        )

    return parameter(scene, initial, mapping), dict(
        mode="per-element Lame coefficients" if per_element else "per-body Lame coefficients",
        lambda_convention="3-D native lambda=lambda_Lame+mu; 2-D native lambda=lambda_Lame",
        log_bounds=bounds,
        physical_parameter_count=2 * total,
    )


def construct(folder, args, opt, state, reference=False):
    case = folder.name
    bodies = load_bodies(folder, state, args.planar_thickness)
    rhs = state.get("boundary_conditions", {}).get("rhs", [0.0, 0.0, 0.0])
    gravity = -np.pad(np.asarray(rhs, dtype=float), (0, 3 - len(rhs)))
    cfg = config(
        args,
        contact=state.get("contact", {}).get("enabled", False),
        friction=state.get("contact", {}).get("friction_coefficient", 0.0) != 0,
        d_hat=state.get("contact", {}).get("dhat", 0.001),
        gravity=0.0,
    )
    cfg["gravity"] = gravity.reshape(3, 1).tolist()
    cfg["linear_system"]["fem_preconditioner"] = args.preconditioner
    scene = Scene(cfg)
    scale = min(b.scale for b in bodies)
    mu = state.get("contact", {}).get("friction_coefficient", 0.0)
    scene.contact_tabular().default_model(mu, args.resistance * scale)
    static = "time" not in state
    initial_velocities = {
        int(e["id"]): e["value"] for e in state.get("initial_conditions", {}).get("velocity", [])
    }
    for b in bodies:
        base = b.mesh.native()
        lam, mu = lame(b.material, b.mesh.dim)
        density = float(b.material.get("rho", 1.0))
        if b.mesh.dim == 3:
            StableNeoHookean().apply_to(base, ElasticModuli.lame(lam, mu), density)
        else:
            model = (
                LinearElasticShell()
                if b.material["type"] == "LinearElasticity"
                else NeoHookeanShell()
            )
            model.apply_to(base, ElasticModuli2D.lame(lam, mu), density, args.planar_thickness / 2)
        label_surface(base)
        if b.mesh.dim == 3:
            label_triangle_orient(base)
        b.current, b.rest = base.copy(), base.copy()
        view(b.current.positions()).reshape(-1, 3)[:] = initial_guess(b, case)
        view(b.current.vertices().find(builtin.is_fixed)).reshape(-1)[:] = b.masks.all(axis=1)
        if np.any(b.masks):
            masks = b.current.vertices().create("fixed_dofs", np.zeros(3, dtype=np.int32))
            view(masks).reshape(-1, 3)[:] = b.masks
        if static:
            view(b.current.vertices().find(builtin.is_dynamic))[:] = 0
        velocity = np.asarray(initial_velocities.get(b.tag, [0.0, 0.0, 0.0]), dtype=float)
        view(b.current.vertices().find(builtin.velocity)).reshape(-1, 3)[:] = np.pad(
            velocity, (0, 3 - len(velocity))
        )
        forces = b.forces * b.scale
        if np.any(forces):
            FiniteElementExternalForce().apply_to(b.current, np.zeros(3))
            view(b.current.vertices().find("external_force")).reshape(-1, 3)[:] = forces
            view(b.current.vertices().find("external_force/is_constrained")).reshape(-1)[:] = (
                np.any(forces != 0, axis=1)
            )
    p, parameter_description = bind_parameters(scene, bodies, opt, state, case, reference)
    cursor = 0
    for i, b in enumerate(bodies):
        b.slot, _ = (
            scene.objects().create(f"body-{b.tag}-{i}").geometries().create(b.current, b.rest)
        )
        b.slice = slice(cursor, cursor + len(b.mesh.x))
        cursor += len(b.mesh.x)
    if reference:
        engine_config = Engine.default_config()
        engine_config["gpu"]["device"] = args.gpu
        engine_config["extras"]["gui"]["enable"] = False
        engine = Engine("cuda", str(args.output / "world"), engine_config)
        world = World(engine)
        world.init(scene)
        if not world.is_valid():
            raise RuntimeError("Reference scene failed to initialize")
        frames = []
        for frame in range(1, args.frames + 1):
            world.advance()
            if not world.is_valid() or not engine.frame_stats()["converged"]:
                raise RuntimeError(f"Reference frame {frame} did not converge")
            world.retrieve()
            frames.append(
                torch.tensor(
                    np.concatenate(
                        [
                            np.array(view(b.slot.geometry().positions()), copy=True).reshape(-1, 3)
                            for b in bodies
                        ]
                    ),
                    dtype=torch.float64,
                )
            )
        return torch.stack(frames), bodies

    def select(_):
        return torch.cat(
            [
                torch.arange(offset(b.slot), offset(b.slot) + 3 * len(b.mesh.x), dtype=torch.int32)
                for b in bodies
            ]
        )

    demo = Demo(
        case,
        args,
        scene,
        p,
        select,
        lambda x: 0 * x.sum(),
        metadata=dict(
            source=str(folder.name),
            parameterization=parameter_description,
            requested_resistance=args.resistance,
            planar_thickness=args.planar_thickness,
            static_relaxation=static,
            bodies=[
                dict(
                    id=b.tag,
                    vertices=len(b.mesh.x),
                    elements=len(b.mesh.cells),
                    source_material=b.material["type"],
                    native_material=(
                        "StableNeoHookean"
                        if b.mesh.dim == 3
                        else (
                            "LinearElasticShell"
                            if b.material["type"] == "LinearElasticity"
                            else "NeoHookeanShell"
                        )
                    ),
                )
                for b in bodies
            ],
            original_element_order=state.get("space", {}).get("discr_order", 1),
            native_element_order=1,
        ),
    )
    if MODES[case] == "velocity":
        bounds = opt.get("solver", {}).get("nonlinear", {}).get("box_constraints", {}).get("bounds")
        if bounds is not None:
            lo = tensor(bounds[0], p.U())
            hi = tensor(bounds[1], p.U())
            demo.design_projector = lambda u: torch.minimum(torch.maximum(u, lo), hi)
            demo.metadata["accepted_velocity_bounds"] = bounds
    return demo, bodies


class Objectives:
    def __init__(self, demo, bodies, opt, folder, reference=None):
        self.demo, self.bodies, self.opt, self.folder = demo, bodies, opt, folder
        self.reference = reference
        self.markers = {}
        for form in opt["functionals"]:
            if form["type"] == "node-target":
                data = np.loadtxt(folder / form["target_data_path"])
                material = next(b for b in bodies if not b.spec.get("is_obstacle", False))
                ids, weights = embed_points(material.mesh, data[:, :3], form.get("tolerance", 1e-7))
                self.markers[form["target_data_path"]] = (material, ids, weights, data[:, 3:])
        self.last_diagnostics = {}

    def rest(self, b, like):
        x = tensor(b.mesh.x, like)
        if b.shape_indices is not None:
            ids = b.shape_indices.ravel()
            selected = np.flatnonzero(ids >= 0)
            physical = self.demo.parameter.physical_values()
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
        return output.reshape(self.demo.args.frames, -1, 3)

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
        if MODES[self.folder.name] != "shape":
            return
        with torch.no_grad():
            for b in self.bodies:
                if b.shape_indices is None:
                    continue
                x = self.rest(b, self.demo.parameter.U()).numpy()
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
        minimum = 1.0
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
                minimum = min(minimum, float(ratios.min()))
                if not np.isfinite(ratios).all() or np.any(ratios <= 1e-8):
                    raise RejectedTrial("Native rollout contains an inverted or collapsed element")
        self.last_diagnostics["minimum_deformation_jacobian"] = minimum
        if len(trace) > 1:
            size = max(
                np.linalg.norm(np.ptp(np.concatenate([b.mesh.x for b in self.bodies]), axis=0)),
                1e-12,
            )
            self.last_diagnostics["last_frame_relative_motion"] = float(
                np.linalg.norm(trace[-1] - trace[-2], axis=1).max() / size
            )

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
            physical = self.demo.parameter.physical_values()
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

    def form(self, f, trace, frame=None):
        kind = f["type"]
        weight = float(f.get("weight", 1.0))
        if kind == "transient_integral":
            if f.get("integral_type", "uniform") == "final":
                value = self.form(f["static_objective"], trace, len(trace) - 1)
            else:
                value = (
                    self.demo.args.dt
                    * torch.stack(
                        [self.form(f["static_objective"], trace, t) for t in range(len(trace))]
                    ).sum()
                )
            return weight * value
        frame = len(trace) - 1 if frame is None else frame
        zero = trace.sum() * 0
        if kind == "power":
            return weight * self.form(f["objective"], trace, frame).clamp_min(1e-300).pow(
                f["power"]
            )
        if kind == "divide":
            return (
                weight
                * self.form(f["objective"][0], trace, frame)
                / self.form(f["objective"][1], trace, frame)
            )
        if kind == "soft_constraint":
            value = self.form(f["objective"], trace, frame)
            lo, hi = f["soft_bound"]
            return weight * (torch.relu(lo - value).square() + torch.relu(value - hi).square())
        if kind == "volume":
            return weight * sum(
                (self.measures(b, self.rest(b, trace)).sum() for b in self.selected(f)), zero
            )
        if kind == "position":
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
        if kind == "center-target":
            value = zero
            for b in self.selected(f):
                ref = self.reference_body(b)
                a = self.center(b, trace[frame, b.slice], self.rest(b, trace))
                target = self.center(
                    ref, self.reference[0][frame, ref.slice], tensor(ref.mesh.x, trace)
                )
                value = value + (a - target).square().sum()
            return weight * value
        if kind == "node-target":
            b, ids, w, target = self.markers[f["target_data_path"]]
            positions = (
                trace[frame, b.slice][torch.as_tensor(ids, device=trace.device)]
                * tensor(w, trace)[..., None]
            ).sum(1)
            return weight * (positions - tensor(target, trace)).square().sum()
        if kind == "target":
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
        if kind == "function-target":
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
        if kind == "stress_norm":
            value = zero
            for b in self.selected(f):
                rest = self.rest(b, trace)
                norm2 = self.stress(b, trace[frame, b.slice], rest).square().sum(dim=(1, 2))
                value = value + (self.measures(b, rest) * norm2.pow(f.get("power", 2) / 2)).sum()
            return weight * value
        if kind == "boundary_smoothing":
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
        raise ValueError(f"Unsupported native objective type: {kind}")

    def __call__(self, output):
        trace = self.parts(output)
        return sum((self.form(f, trace) for f in self.opt["functionals"]), trace.sum() * 0)


def main(folder, argv=None):
    folder = Path(folder).resolve()
    opt = json.loads((folder / "opt.json").read_text(encoding="utf-8"))
    state = json.loads((folder / opt["states"][0]["path"]).read_text(encoding="utf-8"))
    static = "time" not in state
    cli = parser(f"Native libuipc-diff port: {folder.name}", frames=8, inner=3)
    cli.set_defaults(frames=None, dt=None, resistance=None, newton_tol=1e-8)
    if folder.name == "9_beam":
        # Near-rigid stress/rest derivatives cancel large direct and adjoint
        # terms. The default residual accuracy does not resolve that difference.
        cli.set_defaults(adjoint_tol=1e-20)
    # These full-trajectory/static checks resolve their objectives accurately
    # at this tolerance. Other scenes use the stricter forward default.
    if folder.name in ("12_tentacles", "16_static_microstructure"):
        cli.set_defaults(newton_tol=1e-6)
    source_fd = (
        opt.get("solver", {}).get("nonlinear", {}).get("advanced", {}).get("gradient_fd_eps")
    )
    if source_fd is not None:
        cli.set_defaults(fd_steps=[float(source_fd), 0.3 * float(source_fd)])
    if folder.name == "12_tentacles":
        # The 100-frame contact trajectory needs a smaller local velocity
        # perturbation. Both steps agree with the adjoint without relaxing
        # the FD acceptance threshold (see ADDITIONAL_EXAMPLES.md).
        cli.set_defaults(fd_steps=[3e-5, 1e-5])
    cli.add_argument("--preconditioner", choices=["diag", "mas"], default="mas")
    cli.add_argument(
        "--planar-thickness",
        type=float,
        default=1e-6,
        help="Positive planar thickness; membrane mass, loads and contact resistance scale together",
    )
    args = cli.parse_args(argv)
    if args.planar_thickness <= 0:
        raise ValueError("planar-thickness must be positive")
    bodies = load_bodies(folder, state, args.planar_thickness)
    if args.dt is None:
        if static:
            size = np.linalg.norm(np.ptp(np.concatenate([b.mesh.x for b in bodies]), axis=0))
            scale = max(
                np.sqrt(float(b.material.get("rho", 1.0)) / float(b.material["E"])) for b in bodies
            )
            args.dt = max(10 * size * scale, 0.001)
        else:
            # Preserve the two-second friction task, but resolve its late
            # contact dynamics with the native integrator (200 frames).
            args.dt = 0.01 if folder.name == "18_friction_bunny" else float(state["time"]["dt"])
    if args.frames is None:
        args.frames = 8 if static else int(round(float(state["time"]["tend"]) / args.dt))
    if args.resistance is None:
        args.resistance = (
            float(state.get("solver", {}).get("contact", {}).get("barrier_stiffness", 1e5))
            / args.dt**2
        )
    args = prepare(args, folder.name)
    demo, bodies = construct(folder, args, opt, state)
    reference = None
    if len(opt["states"]) > 1:
        print(f"Generating native reference: {args.frames} frames, dt={args.dt:g}", flush=True)
        target_state = json.loads((folder / opt["states"][1]["path"]).read_text(encoding="utf-8"))
        target_args = copy.copy(args)
        target_args.output = args.output / "reference"
        target_args.output.mkdir()
        reference = construct(folder, target_args, opt, target_state, reference=True)
    objectives = Objectives(demo, bodies, opt, folder, reference)
    demo.loss = objectives
    demo.design_check = objectives.check_design
    demo.state_check = objectives.check_states
    demo.extra_report = lambda output: dict(objective_diagnostics=objectives.last_diagnostics)
    if objectives.markers:
        demo.targets = np.concatenate([entry[3] for entry in objectives.markers.values()])
    # Normalize optimizer arithmetic once. The objective definition, reporting
    # and finite-difference checks retain the original physical weights.
    initial_loss = demo.evaluate()[0].item()
    demo.optimizer_scale = 1 / max(abs(initial_loss), 1e-12)
    return run(demo)

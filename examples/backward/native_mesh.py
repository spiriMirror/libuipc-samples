"""Input geometry and boundary selections for the native baseline ports.

The bundled Gmsh files include ASCII and binary meshes. Using meshio avoids
silently loading a 2-D MSH as a point cloud in the tetrahedron-only native reader.
No contact detection or collision representation is implemented here.
"""

from dataclasses import dataclass
from pathlib import Path
from itertools import combinations
import ast
import operator
import numpy as np


@dataclass
class Mesh:
    x: np.ndarray
    cells: np.ndarray
    source: Path

    @property
    def dim(self):
        return self.cells.shape[1] - 1

    def boundary(self):
        if self.dim == 3:
            faces = self.cells[:, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]].reshape(-1, 3)
        else:
            faces = self.cells[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        _, inverse, counts = np.unique(
            np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        return faces[counts[inverse] == 1]

    def measure(self):
        edges = np.stack(
            [self.x[self.cells[:, i]] - self.x[self.cells[:, 0]] for i in range(1, self.dim + 1)],
            axis=-1,
        )
        if self.dim == 3:
            return np.abs(np.linalg.det(edges)) / 6
        return np.linalg.norm(np.cross(edges[:, :, 0], edges[:, :, 1]), axis=1) / 2

    def nodal_weights(self):
        weights = np.zeros(len(self.x))
        np.add.at(
            weights, self.cells.ravel(), np.repeat(self.measure() / (self.dim + 1), self.dim + 1)
        )
        return weights

    def native(self, positions=None):
        from uipc.geometry import tetmesh, trimesh

        return (tetmesh if self.dim == 3 else trimesh)(
            np.ascontiguousarray(self.x if positions is None else positions),
            np.ascontiguousarray(self.cells, dtype=np.int32),
        )


def read_mesh(path):
    import meshio

    path = Path(path)
    source = meshio.read(path)
    x = np.asarray(source.points, dtype=np.float64)
    if x.shape[1] < 3:
        x = np.pad(x, ((0, 0), (0, 3 - x.shape[1])))
    x = x[:, :3]
    triangles, tets = [], []
    for block in source.cells:
        if block.type in ("triangle", "triangle6"):
            triangles.append(block.data[:, :3])
        elif block.type in ("tetra", "tetra10"):
            tets.append(block.data[:, :4])
        elif block.type == "quad":
            triangles.extend([block.data[:, [0, 1, 2]], block.data[:, [0, 2, 3]]])
    blocks = tets if tets else triangles
    if not blocks:
        raise ValueError(f"No triangles or tetrahedra in {path}")
    cells = np.asarray(np.concatenate(blocks), dtype=np.int32)
    used = np.unique(cells)
    inverse = -np.ones(len(x), dtype=np.int32)
    inverse[used] = np.arange(len(used), dtype=np.int32)
    x, cells = x[used], inverse[cells]
    if cells.shape[1] == 4:
        edges = np.stack([x[cells[:, j]] - x[cells[:, 0]] for j in (1, 2, 3)], axis=-1)
        negative = np.linalg.det(edges) < 0
        cells[negative, 0], cells[negative, 1] = (
            cells[negative, 1].copy(),
            cells[negative, 0].copy(),
        )
    result = Mesh(x, cells, path)
    if not np.isfinite(x).all() or np.any(result.measure() <= 0):
        raise ValueError(f"Degenerate or nonfinite input mesh: {path}")
    return result


def transformed(mesh, spec):
    transform = spec.get("transformation", {})
    scale = np.asarray(transform.get("scale", 1.0), dtype=float).reshape(-1)
    if scale.size == 1:
        scale = np.repeat(scale, 3)
    if scale.size == 2:
        scale = np.r_[scale, 1.0]
    angles = np.asarray(transform.get("rotation", [0.0, 0.0, 0.0]), dtype=float).reshape(-1)
    if angles.size == 1:
        angles = np.array([0.0, 0.0, angles[0]])
    R = np.eye(3)
    for axis, angle in enumerate(np.deg2rad(angles)):
        c, s = np.cos(angle), np.sin(angle)
        local = (
            np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
            if axis == 0
            else (
                np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
                if axis == 1
                else np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            )
        )
        R = local @ R
    translation = np.asarray(transform.get("translation", [0.0, 0.0, 0.0]), dtype=float)
    translation = np.pad(translation, (0, 3 - len(translation)))
    return Mesh((mesh.x * scale) @ R.T + translation, mesh.cells.copy(), mesh.source)


def regions(mesh, selection):
    facets = mesh.boundary()
    centers = mesh.x[facets].mean(axis=1)
    lo, hi = mesh.x.min(0), mesh.x.max(0)
    labels = np.zeros(len(facets), dtype=np.int32)
    if isinstance(selection, (int, float)):
        labels[:] = int(selection)
    elif isinstance(selection, list):
        assigned = np.zeros(len(facets), dtype=bool)
        for entry in selection:
            mask = np.ones(len(facets), dtype=bool)
            if "box" in entry:
                box = np.asarray(entry["box"], dtype=float)
                d = box.shape[1]
                if entry.get("relative", False):
                    box = lo[:d] + box * (hi - lo)[:d]
                mask = ((centers[:, :d] >= box[0]) & (centers[:, :d] <= box[1])).all(axis=1)
            elif "axis" in entry:
                axis = entry["axis"]
                if isinstance(axis, str):
                    axis = (1 if not axis.startswith("-") else -1) * ("xyz".index(axis[-1]) + 1)
                dim = abs(axis) - 1
                position = float(entry["position"])
                if entry.get("relative", False):
                    position = lo[dim] + position * (hi[dim] - lo[dim])
                mask = centers[:, dim] >= position if axis > 0 else centers[:, dim] <= position
            use = mask & ~assigned
            labels[use] = entry["id"]
            assigned |= use
    else:
        tolerance = float((selection or {}).get("threshold", 1e-6))
        # PolyFEM's axis-aligned 2-D boundary convention: left, bottom, right, top.
        for dim in range(mesh.dim):
            labels[np.abs(centers[:, dim] - lo[dim]) <= tolerance] = dim + 1
            labels[np.abs(centers[:, dim] - hi[dim]) <= tolerance] = mesh.dim + dim + 1
    vertices = {int(tag): np.unique(facets[labels == tag]) for tag in np.unique(labels)}
    return facets, labels, vertices


def expression(value, x):
    """Evaluate the small arithmetic/sin/cos expressions in the bundled JSON."""
    use_torch = not isinstance(x, np.ndarray)
    if use_torch:
        import torch

        def convert(v):
            return torch.as_tensor(v, dtype=x.dtype, device=x.device)

    if isinstance(value, (int, float)):
        return (
            torch.full((len(x),), float(value), dtype=x.dtype, device=x.device)
            if use_torch
            else np.full(len(x), float(value))
        )
    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
    }
    functions = (
        {
            name: (lambda v, name=name: getattr(torch, name)(convert(v)))
            for name in ("sin", "cos", "sqrt", "exp")
        }
        if use_torch
        else {"sin": np.sin, "cos": np.cos, "sqrt": np.sqrt, "exp": np.exp}
    )

    def evaluate(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in ("x", "y", "z"):
            return x[:, "xyz".index(node.id)]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -evaluate(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](evaluate(node.left), evaluate(node.right))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in functions
            and len(node.args) == 1
        ):
            return functions[node.func.id](evaluate(node.args[0]))
        raise ValueError(f"Unsupported expression in baseline input: {value!r}")

    result = evaluate(ast.parse(value.replace("^", "**"), mode="eval").body)
    return (
        torch.broadcast_to(convert(result), (len(x),))
        if use_torch
        else np.broadcast_to(result, (len(x),)).copy()
    )


def boundary_conditions(mesh, spec, conditions):
    facets, labels, vertex_regions = regions(mesh, spec.get("surface_selection"))
    masks = np.zeros((len(mesh.x), 3), dtype=np.int32)
    target = mesh.x.copy()
    if mesh.dim == 2:
        masks[:, 2] = 1
    if spec.get("is_obstacle", False):
        masks[:] = 1
    for entry in conditions.get("dirichlet_boundary", []):
        vertices = vertex_regions.get(entry["id"], np.empty(0, dtype=int))
        dimensions = entry.get("dimension", [True] * mesh.dim)
        for axis, enabled in enumerate(dimensions):
            if enabled:
                masks[vertices, axis] = 1
                target[vertices, axis] += expression(entry["value"][axis], mesh.x[vertices])
    forces = np.zeros_like(mesh.x)
    for entry in conditions.get("neumann_boundary", []):
        selected = facets[labels == entry["id"]]
        if not len(selected):
            continue
        if mesh.dim == 3:
            size = (
                np.linalg.norm(
                    np.cross(
                        mesh.x[selected[:, 1]] - mesh.x[selected[:, 0]],
                        mesh.x[selected[:, 2]] - mesh.x[selected[:, 0]],
                    ),
                    axis=1,
                )
                / 2
            )
        else:
            size = np.linalg.norm(mesh.x[selected[:, 1]] - mesh.x[selected[:, 0]], axis=1)
        points = mesh.x[selected].mean(axis=1)
        force = np.zeros((len(selected), 3))
        for axis, value in enumerate(entry["value"]):
            force[:, axis] = expression(value, points) * size / mesh.dim
        for j in range(mesh.dim):
            np.add.at(forces, selected[:, j], force)
    return masks, target, forces, (facets, labels, vertex_regions)


def embed_points(mesh, points, tolerance=1e-7):
    """Material-point observations, evaluated with linear element shape functions."""
    if mesh.dim != 3:
        raise ValueError("Marker files in these baselines require tetrahedra")
    cells = mesh.cells
    origin = mesh.x[cells[:, 0]]
    D = np.stack([mesh.x[cells[:, j]] - origin for j in (1, 2, 3)], axis=-1)
    inverse = np.linalg.inv(D)
    selected, weights = [], []
    for point in np.asarray(points):
        coordinates = np.einsum("eij,ej->ei", inverse, point - origin)
        bary = np.column_stack([1 - coordinates.sum(axis=1), coordinates])
        candidates = np.flatnonzero(bary.min(axis=1) >= -1e-7)
        if len(candidates):
            cell = int(candidates[0])
            selected.append(cells[cell])
            weights.append(bary[cell])
        else:
            distances = np.linalg.norm(mesh.x - point, axis=1)
            vertex = int(distances.argmin())
            if distances[vertex] > tolerance:
                raise ValueError(
                    f"Reference marker {point} is outside the mesh (nearest vertex {distances[vertex]:.3g})"
                )
            selected.append([vertex] * 4)
            weights.append([1.0, 0.0, 0.0, 0.0])
    return np.asarray(selected, dtype=np.int64), np.asarray(weights, dtype=np.float64)

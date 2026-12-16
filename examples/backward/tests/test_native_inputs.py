"""CPU checks for source geometry, selections and physical observation maps."""

from pathlib import Path
import sys
import json
from importlib import import_module
from typing import get_type_hints
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from native_mesh import read_mesh, transformed, boundary_conditions, expression, embed_points
affine_points = import_module("6_diff_Qs.main").affine_points

CASES = sorted(ROOT.glob("*/opt.json"))


def test_body_slice_annotation_resolves_to_builtin_slice():
    from fem_data import Body

    assert Body.slice is None
    assert get_type_hints(Body)["slice"] == slice | None


@pytest.mark.parametrize("opt_path", CASES, ids=lambda p: p.parent.name)
def test_every_original_input_mesh_loads_with_nonzero_elements(opt_path):
    opt = json.loads(opt_path.read_text())
    for state_file in opt["states"]:
        state = json.loads((opt_path.parent / state_file["path"]).read_text())
        for g in state["geometry"]:
            mesh_path = opt_path.parent / g["mesh"]
            assert mesh_path.resolve().is_relative_to(opt_path.parent)
            mesh = transformed(read_mesh(mesh_path), g)
            assert mesh.dim in (2, 3)
            assert len(mesh.cells) > 0
            assert np.all(mesh.measure() > 0)
            assert np.unique(mesh.cells).size == len(mesh.x)
            masks, target, forces, _ = boundary_conditions(
                mesh, g, state.get("boundary_conditions", {})
            )
            assert masks.shape == mesh.x.shape
            assert np.isfinite(target).all() and np.isfinite(forces).all()
            if mesh.dim == 2:
                assert np.all(masks[:, 2] == 1)


def test_affine_observation_uses_native_row_order():
    A = torch.tensor([[1.0, 0.2, 0.3], [-0.1, 0.8, 0.05], [0.02, -0.03, 1.1]], dtype=torch.float64)
    p = torch.tensor([0.2, -0.3, 0.7], dtype=torch.float64)
    q = torch.cat([p, A.flatten()])
    x = torch.tensor([[0.1, 0.4, -0.7], [-0.2, 0.3, 0.1]], dtype=torch.float64)
    torch.testing.assert_close(affine_points(q, x), x @ A.T + p)


def test_function_target_expression_retains_autograd():
    x = torch.tensor([[0.2, 0.3, 0.0], [-0.7, 0.1, 0.0]], dtype=torch.float64, requires_grad=True)
    y = expression("(y+0.3-0.7*sin(x))^2", x)
    (g,) = torch.autograd.grad(y.sum(), x)
    residual = x[:, 1] + 0.3 - 0.7 * torch.sin(x[:, 0])
    torch.testing.assert_close(g[:, 0], -1.4 * residual * torch.cos(x[:, 0]))
    torch.testing.assert_close(g[:, 1], 2 * residual)
    with pytest.raises(ValueError):
        expression("__import__('os').getcwd()", x)


@pytest.mark.parametrize("case", ["15_static_cube", "16_static_microstructure"])
def test_supplied_markers_reconstruct_in_reference_geometry(case):
    folder = ROOT / case
    opt = json.loads((folder / "opt.json").read_text())
    state = json.loads((folder / opt["states"][0]["path"]).read_text())
    geometry = state["geometry"][0]
    mesh = transformed(read_mesh(folder / geometry["mesh"]), geometry)
    data = np.loadtxt(folder / "data.txt")
    tol = opt["functionals"][0].get("tolerance", 1e-7)
    cells, weights = embed_points(mesh, data[:, :3], tol)
    points = (mesh.x[cells] * weights[..., None]).sum(1)
    np.testing.assert_allclose(points, data[:, :3], atol=tol, rtol=0)


def test_sine_boundary_ids_and_prescribed_displacements():
    folder = ROOT / "13_sine_bar"
    state = json.loads((folder / "run-new.json").read_text())
    g = state["geometry"][0]
    mesh = transformed(read_mesh(folder / g["mesh"]), g)
    masks, target, _, (_, _, vertices) = boundary_conditions(mesh, g, state["boundary_conditions"])
    np.testing.assert_allclose(target[vertices[1], 0], -3.0)
    np.testing.assert_allclose(target[vertices[3], 0], 3.0)
    assert np.all(masks[vertices[1], :2])
    assert np.all(masks[vertices[3], :2])

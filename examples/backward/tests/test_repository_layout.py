"""Check the numbered sample layout, assets, and relocated entry points."""

import json
from importlib import import_module
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLES_ROOT = ROOT.parents[1]
FORWARD = ROOT.parent / "forward"
sys.path.insert(0, str(ROOT))
from validate_examples import ADDITIONAL, CORE, CORE_VARIANTS


def test_numbered_examples_and_validation_discovery():
    directories = sorted(
        (path for path in ROOT.iterdir()
         if path.is_dir() and path.name.split("_", 1)[0].isdigit()),
        key=lambda path: int(path.name.split("_", 1)[0]),
    )
    assert [int(path.name.split("_", 1)[0]) for path in directories] == list(range(20))
    assert [int(path.split("_", 1)[0]) for path in ADDITIONAL] == list(range(8, 20))
    assert set(CORE).isdisjoint(ADDITIONAL)
    assert len(CORE + ADDITIONAL) == len(set(CORE + ADDITIONAL)) == 20
    assert CORE_VARIANTS == {"6_diff_Qs/main.py": "two"}
    assert not (ROOT / "diffipc-comparison").exists()
    assert not list(ROOT.glob("**/fig6_static_bridge"))


def test_forward_examples_resolve_original_assets_from_another_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    numbers = sorted(int(path.name.split("_", 1)[0])
                     for path in FORWARD.iterdir()
                     if path.is_dir() and path.name.split("_", 1)[0].isdigit())
    assert numbers == list(range(54))
    for helper in FORWARD.glob("*/asset_dir.py"):
        scope = runpy.run_path(str(helper))
        if "AssetDir" in scope:
            assert Path(scope["AssetDir"].asset_path()) == SAMPLES_ROOT / "assets", helper
        else:
            assert scope["urdf_path"]().is_file(), helper
    paths = runpy.run_path(str(FORWARD / "45_robot_hand" / "paths.py"))
    assert Path(paths["urdf_dir"]()) == SAMPLES_ROOT / "assets" / "sim_data" / "urdf"


def test_backward_examples_use_separate_assets(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bunny = import_module("1_diff_bunny_bump.main")
    assets = bunny.parser("Asset path check", frames=1).parse_args([]).assets
    assert assets == ROOT / "assets"
    for relative in (
        "sim_data/tetmesh/bunny0.msh",
        "sim_data/trimesh/cube.obj",
        "sim_data/trimesh/cube2.obj",
        "sim_data/trimesh/grid10x10.obj",
    ):
        mesh = assets / relative
        assert mesh.is_file()
        assert mesh.resolve().is_relative_to(ROOT)
        forward_mesh = SAMPLES_ROOT / "assets" / relative
        if forward_mesh.exists():
            assert not mesh.samefile(forward_mesh)


@pytest.mark.parametrize("relative", ADDITIONAL)
def test_notebook_setup_resolves_launcher_and_output(monkeypatch, relative):
    case = (ROOT / relative).parent
    notebook = json.loads((case / "optimize.ipynb").read_text(encoding="utf-8"))
    setup = next(cell for cell in notebook["cells"] if cell["cell_type"] == "code")
    for start in (SAMPLES_ROOT, case):
        monkeypatch.chdir(start)
        namespace = {}
        exec(compile("".join(setup["source"]), str(case / "optimize.ipynb"), "exec"),
             namespace)
        assert Path(namespace["command"][1]) == case / "main.py"
        assert namespace["run_dir"].parent == (
            SAMPLES_ROOT / "output" / "examples" / "backward" / case.name
        )


@pytest.mark.parametrize("relative", ADDITIONAL)
def test_relocated_launcher_imports_from_an_unrelated_working_directory(tmp_path, relative):
    result = subprocess.run(
        [sys.executable, "-X", "utf8", str(ROOT / relative), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--headless" in result.stdout



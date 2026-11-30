"""Check the CUDA backend and the differentiable Python interface."""

import argparse
import json
from pathlib import Path
import platform
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch
import uipc
from uipc import Engine, Logger, Scene, World, builtin, view
from uipc.constitution import Particle
from uipc.geometry import pointcloud
from uipc.torch import DiffSimModule, DiffSimParameter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example_runtime import RejectedTrial

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT.parents[1] / "output" / "examples" / "backward"


def main(argv=None):
    cli = parser(__doc__, frames=2)
    cli.set_defaults(headless=True, epochs=0)
    name = "0_check_libuipc"
    args = prepare(cli.parse_args(argv), name)

    cfg = Scene.default_config()
    cfg["dt"] = args.dt
    cfg["gravity"] = [[0.0], [0.0], [0.0]]
    cfg["contact"]["enable"] = False
    cfg["contact"]["friction"]["enable"] = True
    cfg["contact"]["d_hat"] = 0.001
    cfg["newton"]["semi_implicit"]["enable"] = 0
    cfg["newton"]["velocity_tol"] = args.newton_tol
    cfg["newton"]["velocity_tol_relative"] = 0.0
    cfg["linear_system"]["tol_rate"] = 1e-10
    cfg["diff_sim"]["linear_system"]["tol_rate"] = args.adjoint_tol
    scene = Scene(cfg)
    mesh = pointcloud(np.array([[0.0, 0.0, 0.0]]))
    Particle().apply_to(mesh, 1000.0, 0.01)
    attribute(mesh.vertices(), builtin.velocity, np.zeros(3))
    # P[0] controls the probe's initial x velocity; y and z are unbound.
    mesh.vertices().create("diff/velocity", np.array([0, -1, -1], dtype=np.int32))
    body, _ = scene.objects().create("probe").geometries().create(mesh)

    parameters = DiffSimParameter(scene, size=1)
    with torch.no_grad():
        parameters.U().copy_(torch.as_tensor([1.0], dtype=torch.float64).reshape(-1))
        parameters.sync()
    engine_config = Engine.default_config()
    engine_config["gpu"]["device"] = args.gpu
    engine_config["extras"]["gui"]["enable"] = not args.headless
    engine = Engine("cuda", str(args.output / "world"), engine_config)
    world = World(engine)
    world.init(scene)
    if not world.is_valid():
        raise RuntimeError("Scene initialization failed; see the native run directory")

    def select(info):
        if not engine.frame_stats()["converged"]:
            raise RejectedTrial(f"Forward frame {info.frame()} did not converge")
        return torch.tensor([offset(body)], dtype=torch.int32)

    model = DiffSimModule(world, end_frame=args.frames, parm=parameters, dof_select=select)

    def objective():
        x = model()
        return x.sum(), x

    example = SimpleNamespace(
        name=name, args=args, scene=scene, engine=engine, world=world,
        module=model, parameter=parameters, objective=objective,
        metadata=dict(check="free particle initial-velocity gradient"),
        targets=None, slots=[], design_check=None, extra_report=None, design_projector=None,
    )

    example.initial_design = parameters.U().detach().clone()
    example.trace = []
    example.forward_evaluations = example.backward_evaluations = 0
    example.fd_status = example.initial_objective = None
    example.optimizer_scale = 1.0
    example.evaluate = lambda grad=False: evaluate(example, grad)
    example.restore = lambda design: restore(example, design)
    loss, _ = example.evaluate(grad=True)
    loss.backward()
    expected = args.dt * args.frames * (args.frames + 1) / 2
    torch.testing.assert_close(
        parameters.U().grad, torch.tensor([expected], dtype=torch.float64), rtol=1e-9, atol=1e-10
    )
    example.backward_evaluations += 1
    report(example)
    print("CUDA forward and backward checks passed.")
    print("pyuipc:", uipc.__file__, "version", uipc.__version__)
    print("PyTorch:", torch.__version__)
    return 0


# Workspace and evidence for this script.
def evaluate(example, grad=False):
    if example.design_check:
        example.design_check()
    with torch.set_grad_enabled(grad):
        value, output = example.objective()
    example.forward_evaluations += 1
    if value.ndim != 0:
        raise RuntimeError("The objective must be a scalar")
    if not bool(torch.isfinite(value)):
        raise RejectedTrial("The objective must be finite")
    return value, output

def restore(example, design):
    recover_initial_frame(example)
    with torch.no_grad():
        previous = example.parameter.U().detach().clone()
        try:
            example.parameter.U().copy_(design)
            if example.design_check:
                example.design_check()
            example.parameter.sync()
        except Exception:
            example.parameter.U().copy_(previous)
            raise

def recover_initial_frame(example):
    if not example.world.recover(0) or example.world.frame() != 0:
        raise RuntimeError("Could not recover the simulation checkpoint at frame 0")

def reset(example):
    recover_initial_frame(example)
    example.parameter.sync()
    example.world.retrieve()


def report(example, fd=None):
    value, output = example.evaluate()
    example.world.retrieve()
    record = dict(
        name=example.name,
        frames=example.args.frames,
        dt=example.args.dt,
        backend_version=uipc.__version__,
        torch_version=torch.__version__,
        python_version=platform.python_version(),
        configuration={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(example.args).items()
        },
        metadata=example.metadata,
        initial_design=example.initial_design.tolist(),
        design=example.parameter.U().detach().tolist(),
        physical_parameters=example.parameter.physical_values().detach().tolist(),
        final_loss=value.item(),
        initial_loss=(
            example.initial_objective
            if example.initial_objective is not None
            else (example.trace[0]["before"] if example.trace else None)
        ),
        observed_dofs=output.detach().tolist(),
        finite_differences=fd,
        finite_difference_status=example.fd_status,
        optimization=example.trace,
        forward_evaluations=example.forward_evaluations,
        backward_evaluations=example.backward_evaluations,
    )
    record["optimizer_objective_scale"] = example.optimizer_scale
    if example.extra_report:
        record.update(example.extra_report(output))
    (example.args.output / "results.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    if example.slots:
        transforms = {
            str(i): np.array(view(slot.geometry().transforms()), copy=True)
            for i, slot in enumerate(example.slots)
        }
        np.savez(example.args.output / "final_transforms.npz", **transforms)
    return record


def parser(description, *, frames, dt=0.01, inner=10):
    cli = argparse.ArgumentParser(description=description)
    display = cli.add_mutually_exclusive_group()
    display.add_argument("--headless", action="store_true")
    display.add_argument("--gui", action="store_true")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--assets", type=Path, default=ROOT / "assets")
    cli.add_argument("--optimizer", choices=("default", "pure_gradient_descent"), default="default")
    for name, kind, default in (
        ("frames", int, frames), ("dt", float, dt), ("epochs", int, 3),
        ("inner-iterations", int, inner), ("lr", float, 1.0), ("gpu", int, 0),
        ("resistance", float, 1e9), ("newton-tol", float, 1e-8),
        ("adjoint-tol", float, 1e-14), ("search-radius", float, 1.0),
        ("fd-atol", float, 5e-6), ("fd-rtol", float, 2e-3),
        ("fd-max-probes", int, 7), ("fd-directions", int, 3),
    ):
        cli.add_argument("--" + name, type=kind, default=default)
    cli.add_argument("--fd-steps", type=float, nargs="+", default=[1e-4, 3e-5])
    for name in ("verbose", "fd", "fd-after-first-step", "gui-smoke"):
        cli.add_argument("--" + name, action="store_true")
    return cli


def reserve_run_directory(requested, default):
    run = (requested or default).resolve()
    run.parent.mkdir(parents=True, exist_ok=True)
    if requested is None:
        try:
            run.mkdir()
        except FileExistsError:
            run = Path(tempfile.mkdtemp(prefix=run.name + "-", dir=run.parent))
    else:
        run.mkdir(exist_ok=True)
        if any(run.iterdir()):
            raise FileExistsError(f"Refusing to overwrite an existing run: {run}")
    # An explicit empty directory can otherwise be selected twice before the
    # first Engine has written anything. Only one process can claim it.
    (run / ".uipc-run").touch(exist_ok=False)
    return run


def prepare(args, name):
    if args.headless and args.gui_smoke:
        raise ValueError("gui-smoke requires the interactive viewer")
    if args.fd_after_first_step:
        if not args.headless or args.epochs < 1:
            raise ValueError("fd-after-first-step requires headless mode and at least one epoch")
        args.fd = True
    if args.frames < 1 or args.epochs < 0 or args.inner_iterations < 1:
        raise ValueError("frames/inner-iterations must be positive and epochs nonnegative")
    if not np.isfinite(args.search_radius) or args.search_radius <= 0:
        raise ValueError("search-radius must be finite and positive")
    controls = np.array([args.dt, args.lr, args.newton_tol], dtype=float)
    if not np.isfinite(controls).all() or np.any(controls <= 0):
        raise ValueError("dt, lr and newton-tol must be finite and positive")
    if not np.isfinite(args.adjoint_tol) or not 0 < args.adjoint_tol < 1:
        raise ValueError("adjoint-tol must be finite and strictly between zero and one")
    if not np.isfinite(args.resistance) or args.resistance < 0:
        raise ValueError("Differentiation requires a finite nonnegative contact resistance")
    if args.gpu < 0 or any(not np.isfinite(step) or step <= 0 for step in args.fd_steps):
        raise ValueError("GPU index must be nonnegative and FD steps positive")
    tolerances = np.array([args.fd_atol, args.fd_rtol])
    if not np.isfinite(tolerances).all() or np.any(tolerances < 0) or not np.any(tolerances > 0):
        raise ValueError("FD tolerances must be finite and nonnegative, with at least one positive")
    if args.fd_directions < 1:
        raise ValueError("fd-directions must be positive")
    if args.fd_max_probes < 2:
        raise ValueError("fd-max-probes must be at least two")
    args.assets = args.assets.resolve()
    if not args.assets.is_dir():
        raise FileNotFoundError(f"Assets directory not found: {args.assets}")
    args.output = reserve_run_directory(
        args.output, OUTPUT_ROOT / name / time.strftime("%Y%m%d-%H%M%S")
    )
    Logger.set_level(Logger.Level.Info if args.verbose else Logger.Level.Warn)
    return args


def attribute(collection, name, value):
    found = collection.find(name)
    return found if found is not None else collection.create(name, value)


def offset(slot):
    return int(np.asarray(view(slot.geometry().meta().find(builtin.dof_offset))).reshape(-1)[0])

if __name__ == "__main__":
    raise SystemExit(main())

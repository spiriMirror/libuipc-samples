"""Check the CUDA backend and the differentiable Python interface."""

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import uipc
from uipc import Engine, Logger, Scene, World, builtin, view
from uipc.constitution import Particle
from uipc.geometry import pointcloud
from uipc.torch import DiffSimModule, DiffSimParameter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example_runtime import RejectedTrial


def build_case(args, workspace):
    args.dt = 0.01
    cfg = Scene.default_config()
    cfg["dt"] = args.dt
    cfg["gravity"] = [[0.0], [0.0], [0.0]]
    cfg["contact"]["enable"] = False
    cfg["contact"]["friction"]["enable"] = True
    cfg["contact"]["d_hat"] = 0.001
    cfg["newton"]["semi_implicit"]["enable"] = 0
    cfg["newton"]["velocity_tol"] = 1e-8
    cfg["newton"]["velocity_tol_relative"] = 0.0
    cfg["linear_system"]["tol_rate"] = 1e-10
    cfg["diff_sim"]["linear_system"]["tol_rate"] = 1e-14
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
    Logger.set_level(Logger.Level.Warn)
    engine_config = Engine.default_config()
    engine_config["gpu"]["device"] = args.gpu
    engine_config["extras"]["gui"]["enable"] = not args.headless
    engine = Engine("cuda", str(workspace), engine_config)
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

    def check():
        loss, _ = objective()
        loss.backward()
        expected = args.dt * args.frames * (args.frames + 1) / 2
        torch.testing.assert_close(
            parameters.U().grad, torch.tensor([expected], dtype=torch.float64),
            rtol=1e-9, atol=1e-10,
        )

    return scene, world, parameters, objective, check, None, None


def attribute(collection, name, value):
    found = collection.find(name)
    return found if found is not None else collection.create(name, value)


def offset(slot):
    return int(np.asarray(view(slot.geometry().meta().find(builtin.dof_offset))).reshape(-1)[0])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(headless=True, epochs=0, inner_iterations=10)
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args(argv)

def main(argv=None):
    args = parse_args(argv)
    output = Path(__file__).resolve().parents[3] / "output" / "examples" / "backward"
    output.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix="0_check_libuipc-", dir=output))
    scene, world, parameters, objective, step, restore, targets = build_case(args, workspace)
    step()
    print(f"CUDA forward and backward checks passed with pyuipc {uipc.__version__}.")


if __name__ == "__main__":
    main()

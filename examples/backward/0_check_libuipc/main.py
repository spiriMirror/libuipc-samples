"""Check the CUDA backend and the differentiable Python interface."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import uipc
from uipc import Scene, builtin, view
from uipc.constitution import Particle
from uipc.geometry import pointcloud
from example_runtime import Demo, parser, prepare, config, parameter, attribute, offset


def main():
    cli = parser(__doc__, frames=2)
    cli.set_defaults(headless=True, epochs=0)
    args = prepare(cli.parse_args(), "0_check_libuipc")
    scene = Scene(config(args, contact=False, gravity=0.0))
    mesh = pointcloud(np.array([[0.0, 0.0, 0.0]]))
    Particle().apply_to(mesh, 1000.0, 0.01)
    attribute(mesh.vertices(), builtin.velocity, np.zeros(3))
    mesh.vertices().create("diff/velocity", np.array([0, -1, -1], dtype=np.int32))
    body, _ = scene.objects().create("probe").geometries().create(mesh)
    p = parameter(scene, [1.0])
    demo = Demo(
        "0_check_libuipc",
        args,
        scene,
        p,
        lambda _: torch.tensor([offset(body)], dtype=torch.int32),
        lambda x: x.sum(),
        metadata=dict(check="free particle initial-velocity gradient"),
    )
    value, _ = demo.evaluate(True)
    value.backward()
    expected = args.dt * args.frames * (args.frames + 1) / 2
    torch.testing.assert_close(
        p.U().grad, torch.tensor([expected], dtype=torch.float64), rtol=1e-9, atol=1e-10
    )
    demo.backward_evaluations += 1
    demo.report()
    print("CUDA forward and backward checks passed.")
    print("pyuipc:", uipc.__file__, "version", uipc.__version__)
    print("PyTorch:", torch.__version__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

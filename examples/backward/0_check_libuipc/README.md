# CUDA and adjoint environment check

Runs a free-particle trajectory and checks its exact initial-velocity derivative. It prints the loaded pyuipc path so an outdated global installation is easy to identify.

From this directory, using the Python environment that contains the updated
differentiable CUDA backend:

```shell
python main.py
python main.py --headless --fd --epochs 3
```

See the [differentiable sample guide](../README.md).
Results use a new directory under the repository's `output/examples/backward/` by default.
Pass `--output` to choose another new directory. Forward frames and optimizer
iterations are separate controls (`--frames` and `--inner-iterations`).

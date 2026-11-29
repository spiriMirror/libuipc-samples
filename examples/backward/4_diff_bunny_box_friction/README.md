# Mesh-contact friction optimization

Optimizes one friction coefficient between the bunny and the support mesh. The terminal x-translation target is 0.5 at frame 30. The target overlay is not a collision object.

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

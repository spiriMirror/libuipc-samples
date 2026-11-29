# Affine initial-translation optimization

The default three-cube case optimizes six initial x/z translations over 300 frames. The two-cube variant optimizes six initial xyz translations over 500 frames. Both use actual DoF offsets and world-space center evaluation. The original velocity-free predictor is retained.

From this directory, using the Python environment that contains the updated
differentiable CUDA backend:

```shell
python main.py
python main.py --headless --fd --epochs 3
python main.py --variant two --headless
```

See the [differentiable sample guide](../README.md).
Results use a new directory under the repository's `output/examples/backward/` by default.
Pass `--output` to choose another new directory. Forward frames and optimizer
iterations are separate controls (`--frames` and `--inner-iterations`).

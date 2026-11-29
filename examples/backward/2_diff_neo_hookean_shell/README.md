# Membrane material optimization

Optimizes the native Neo-Hookean membrane shear coefficient mu while holding lambda fixed. The loss tracks the middle vertices' y coordinates at frame 20, with target -0.2. ElasticModuli2D and the native thickness convention are used.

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

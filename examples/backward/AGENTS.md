# Working on differentiable samples

This directory owns the numbered differentiable examples, their inputs, and
the shared optimization runner. The native adjoint lives in Libuipc's CUDA
backend. When comparing revisions, record both repository commits and the
Python interpreter that loaded `uipc`. Start with the [setup guide](README.md).

Keep the original differentiable meshes under this directory. Do not
substitute a forward asset or merge case-local meshes, even when names match.

## Find the owner of a change

| Question | Where to look |
| --- | --- |
| Which case, parameters, frames and objective? | [Numbered case catalog](README.md). Each case starts with `main.py`. Case 6 selects its scene with `--variant`. |
| Which input file or model drives a port in cases 8–19? | [Additional case notes](ADDITIONAL_EXAMPLES.md), the case's `opt.json` and referenced state files. [native_baselines.py](native_baselines.py) binds parameters and evaluates objectives; [native_mesh.py](native_mesh.py) handles meshes, regions and embedded points. |
| What happens during a rollout, optimization step, preview or gradient check? | [Frontend guide](DIFFERENTIABLE_FRONTEND.md) and [example_runtime.py](example_runtime.py). Follow `Demo.evaluate`, `Demo.check_fd`, `Demo.optimize_once`, then `run` or `show`. The optional negative-gradient line search lives in [pure_gradient_descent.py](pure_gradient_descent.py). |
| Where are supported bindings documented? | In the Libuipc [binding reference](https://github.com/spiriMirror/libuipc/blob/dtest/docs/specification/differentiable_parameters.md). |

## Verify the change

Run from the repository root with the differentiable backend installed in the
active Python environment. Choose the check that exercises the changed behavior.

| Check | Command |
| --- | --- |
| Loaded package and an analytic native CUDA gradient | `python examples/backward/0_check_libuipc/main.py` |
| Input parsing, entry points, optimizer control flow and repository layout | `python -m pytest -q examples/backward/tests` |
| One original 25-frame objective, centered finite differences and one optimizer step | `python examples/backward/1_diff_bunny_bump/main.py --headless --fd --epochs 1` |
| A port through the isolated suite runner | `python examples/backward/validate_examples.py --suite baselines --case 19_bounce_ball --epochs 1` |

The [suite runner](validate_examples.py) executes each case in a fresh
process, saves its console log and records its exit status in `summary.json`.
For an optimizer-specific regression, use the example's own CLI to select
`--optimizer pure_gradient_descent`. Report the case and variant, frame
horizon, optimizer budget and FD stage alongside a loss comparison.

## Interpret evidence

Use the new run's `results.json` to compare the actual input design, mapped
parameters, observed coordinates and accepted losses. For a gradient claim,
inspect the FD verdict and accepted step pairs. The [frontend guide](DIFFERENTIABLE_FRONTEND.md#checking-gradients-and-reading-results)
defines the fields. Runs create local evidence under the ignored `output/examples/backward/`
directory; use a new or empty directory with `--output`.

Use a fresh run when reporting results for the current backend or a changed
objective. Historical migration records remain in the source repository.

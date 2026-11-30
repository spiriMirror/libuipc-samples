# Working on differentiable samples

This directory owns the numbered differentiable examples, their inputs, and
optional validation tools. The native adjoint lives in Libuipc's CUDA
backend. When comparing revisions, record both repository commits and the
Python interpreter that loaded `uipc`. Start with the [setup guide](README.md).

Keep the original differentiable meshes under this directory. Do not
substitute a forward asset or merge case-local meshes, even when names match.
Keep scene setup, parameter binding, DoF selection, the objective, and the
PyTorch step in each example's `main.py`.
Keep the `diff/*` attribute writes and index arrays beside the objects they
control. Do not delegate world initialization, the loss, the optimizer, or
the viewer workflow to a common example runner. Keep report generation,
FD options, and automated viewer tests out of the example scripts.

## Find the owner of a change

| Question | Where to look |
| --- | --- |
| Which case, parameters, frames and objective? | [Numbered case catalog](README.md). Each case starts with `main.py`. Case 6 selects its scene with `--variant`. |
| Which input file or model drives a port in cases 8–19? | The case's `main.py`, its `opt.json` and the referenced state files. See the [additional case notes](ADDITIONAL_EXAMPLES.md). [native_mesh.py](native_mesh.py) reads mesh data and regions. [fem_data.py](fem_data.py) supplies reusable numerical measurements without constructing or running the scene. |
| What happens during a rollout, optimization step, preview or gradient check? | Read `select`, `objective`, `optimize_once`, and the viewer callbacks in the case. [validate_case.py](validate_case.py) tests the same functions, including optional finite differences and viewer actions. |
| Where are supported bindings documented? | In the Libuipc [binding reference](https://github.com/spiriMirror/libuipc/blob/dtest/docs/specification/differentiable_parameters.md). |

## Verify the change

Run from the repository root with the differentiable backend installed in the
active Python environment. Choose the check that exercises the changed behavior.

| Check | Command |
| --- | --- |
| Loaded package and an analytic native CUDA gradient | `python examples/backward/0_check_libuipc/main.py` |
| Input parsing, entry points, optimizer control flow and repository layout | `python -m pytest -q examples/backward/tests` |
| One original 25-frame objective, centered finite differences and one optimizer step | `python examples/backward/validate_examples.py --suite core --case 1_diff_bunny_bump --fd` |
| A port through the isolated suite runner | `python examples/backward/validate_examples.py --suite baselines --case 19_bounce_ball --epochs 1` |

The [suite runner](validate_examples.py) executes each case in a fresh
process, saves its console log and records its exit status in `summary.json`.
For an optimizer-specific regression, use the validation tool to select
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
For a sample-only reorganization, compare the old and new entry points with
the same backend, inputs, frame horizon, and optimizer budget. Compare losses,
design variables, applied parameters, and observed DoFs.

# Running and reading a differentiable example

Each `main.py` sets up the CUDA world and shows what changes, which
values the loss observes, and how PyTorch updates the design.
Case 1 is a small example you can run from the repository root.

```shell
python examples/backward/1_diff_bunny_bump/main.py --headless --fd --epochs 1
```

This checks the gradient at the initial design, performs one optimizer step,
and writes the accepted trajectory's results under the printed output path.
Pass `--output PATH` for a new or empty directory of your choice.
Case 0 provides a separate two-frame installation and gradient check.

## From a design variable to a loss

| Stage | Case 1 |
|---|---|
| Design `U` | Two trainable values initialized to `(4, 0)`. The optional parameter map is the identity here, so the physical vector `P` also equals `(4, 0)`. |
| Bind physical inputs | The first bunny's `diff/velocity` integer matrix maps its x/z translation-velocity entries to indices 0 and 1 of `P`. The other entries hold `-1` and keep their authored values. These bindings are set before world initialization. |
| Run the trajectory | `DiffSimModule` restores frame 0, applies the current physical parameters and advances 25 frames. Its selector returns `None` for frames 1–24 and selects the second bunny's three translation DoFs at frame 25 using its runtime offset. |
| Compute the objective | The selected values form a flat PyTorch tensor `X` of shape `(3,)`. The example computes `10 * receiver_mass * (X - target).square().sum()`, with target `(2, 0, 0)`. |
| Differentiate and update | PyTorch computes the loss derivative with respect to `X`. The native adjoint propagates it through the recorded frames to `P`, and PyTorch propagates it through the parameter map to `U`. The optimizer then proposes a change to `U`. |

For a case with multiple observation frames, the module concatenates the
selected DoFs in frame order, preserving the selector's index order within
each frame. The example reshapes that flat tensor where needed. For a
nonlinear parameter map, distinguish the optimized design from the applied
coefficient. Case 3, for example, optimizes a scalar `u` and sets physical
friction to `(sin(u) + 1) / 2`. See the
[case 1 bindings and objective](1_diff_bunny_bump/main.py),
[case 3 parameter map](3_diff_bunny_ground_friction/main.py), and
[library tutorial for writing your own module](https://github.com/spiriMirror/libuipc/blob/dtest/docs/tutorial/differentiable_simulation.md).

Before calling `world.init(scene)`, write the initial design under
`torch.no_grad()` and call `parameters.sync()`. The world uses the
resulting physical values to initialize the bound attributes. After
initialization, `model()` returns the coordinates selected by `select`.
The example's PyTorch closure evaluates the loss and calls `loss.backward()`
before running another trajectory or changing the design.

```python
with torch.no_grad():
    parameters.U().copy_(initial_design)
    parameters.sync()
world.init(scene)

model = DiffSimModule(world, end_frame=frames, parm=parameters, dof_select=select)
optimizer = torch.optim.LBFGS(model.parameters())
feasibility = DiffSimLR(model, optimizer)

def closure():
    optimizer.zero_grad()
    observed = model()
    loss = loss_from_observations(observed)
    loss.backward()
    return loss

optimizer.step(closure)
```

The samples keep this evaluation and step in `main.py`. The same locally
defined step is used by the viewer and the headless loop. The finite-difference
tool calls the example's own objective on perturbed designs; it does not
construct a separate scene or replace the optimizer.

## Viewer and headless controls

Reset and design restoration require a successful frame-zero recovery. A
failed optimizer attempt restores the previous design at frame zero when the
world remains valid. A completed update displays the accepted terminal state.

| Control | Effect on the world and design |
|---|---|
| **Run / Stop** | Starting a preview restores frame 0 and applies the current design. The viewer advances one frame per update. Stopping pauses the preview, and the next start replays from frame 0. |
| **Reset** | Stops playback and displays frame 0 of the current design. Accepted design updates survive Reset. |
| **Optimize** | Stops playback, takes one outer optimizer step, records the result and displays the terminal state of the accepted design. **Run / Stop** replays its motion. |
| `--headless --epochs N` | Measures the initial loss, runs N outer steps, evaluates the final design and writes the report. |

The viewer's **Parameters** field shows mapped physical values. A red target
marker visualizes the example's `targets` array. The scalar objective and its
observation frames are defined by the example's `objective` and `select` functions.
For example, the three-cube variant tracks centers every ten frames while its
two-cube counterpart scores only the terminal frame. Both viewers display one
frame at a time. See [case 6](6_diff_Qs/main.py).

`--frames` controls the simulation horizon. `--epochs` counts headless
optimizer calls. `--inner-iterations` controls work within each call. The
default uses the optimizer selected by the case, usually L-BFGS. L-BFGS
uses gradients and estimates curvature. With `--optimizer pure_gradient_descent`,
each accepted update follows the negative gradient in design space and up to
`--inner-iterations` step lengths are tested. Each trial can require a full
forward trajectory. The physical Newton solve occurs inside each simulated
frame for either optimizer. See the case's `optimize_once` function or the
[optional gradient descent implementation](pure_gradient_descent.py).

## Checking gradients and reading results

`--fd` compares the derivative of the **same scalar objective with respect
to the design** against finite differences of full forward runs. Up to eight
design coordinates are checked individually. Larger designs use directional
derivatives. Each five-point probe uses four perturbed evaluations. The
runner seeks agreement across two adjacent tested step sizes, restores the
checked design, and reports an unresolved check as a failure. In headless
mode, `--fd-after-first-step` takes one update with one inner iteration before
checking the gradient. That update counts toward the requested `--epochs`,
which must be at least one.

The following fields in `results.json` describe one run.

For the isolated suite, `summary.json` retains each child's exit status.
Missing or invalid result files, or missing requested FD or GUI evidence, mark
the suite failed and add a `validation_error` to the affected row.

| Fields | What they tell you |
|---|---|
| `configuration`, `metadata` | Actual controls and case-specific definitions such as target, chosen axes and sampling frames. |
| `initial_design`, `design`, `physical_parameters` | Starting and final `U`, and the mapped final `P` applied to the scene. |
| `observed_dofs`, `initial_loss`, `final_loss` | Selected simulated output at the final design and reported objective change. Interpret the output using the selector and loss for this case. |
| `optimization` | Per-step loss before and after the update, method, resulting parameters and rejected trials. |
| `finite_difference_status`, `finite_differences` | Verdict, checked design/stage and per-step-size comparisons when FD was requested. |
| `forward_evaluations`, `backward_evaluations` | Recorded evaluation counts. Trial evaluations, FD probes and the final report can add forward calls to an optimization epoch. |

In one run of the command above, case 1 changed `design` from `(4, 0)` to
approximately `(12.449, 2.819)`. Those are the striker's launch velocity
components. The corresponding `observed_dofs` were approximately
`(1.558, -0.039, -0.131)`, the receiver's translation after 25 frames. With
target `(2, 0, 0)`, the loss fell from 83.371 to 21.672. The initial gradient
check passed for both velocity components. Other examples can have different
signs and units. Case 19
minimizes negative integrated height, so a more negative value means a higher
ball at the terminal frame. See the [example catalog](README.md).

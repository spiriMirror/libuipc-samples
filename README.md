# libuipc-samples

A sample library for Libuipc.

The examples are organized by workflow:

- [Forward simulation](examples/forward/): the original Libuipc simulation,
  robotics, and performance examples.
- [Differentiable simulation](examples/backward/): examples that run a forward
  simulation, differentiate a loss, and optimize physical or control parameters.
  See the [setup and validation guide](examples/backward/).

Forward examples use the original [forward assets](assets/sim_data/).
Differentiable examples use their own meshes under
[`examples/backward/assets/`](examples/backward/assets/) or next to the
individual case. Generated data goes to `output/examples/forward/` or
`output/examples/backward/`.

## Featured robotics example

[`52_robot_hand_grasp_apple`](examples/forward/52_robot_hand_grasp_apple/) loads the
sample-45 URDF hand and performs a verified four-finger pick, transfer and
release of a free ABD apple. Run its GUI or use `python main.py --headless 500`
for the full numerical validation.

## Directional cloth example

[`53_anisotropic_cloth`](examples/forward/53_anisotropic_cloth/) compares shared stretch,
a-stiff and b-stiff sheets under identical biaxial loading. Run its GUI or
`python main.py --headless 120 --validate` for numerical checks. It requires
pyuipc built with the new directional cloth API; see the example README.

## Headless performance workloads

Examples 6, 46, 47, 51 and 53 support `python main.py --headless <frames>`
without opening a viewer. They emit `BENCHMARK_RESULT` containing per-frame
wall times, backend iteration/completion statistics and final physical
observables. Throughput runs disable synchronized Timer scopes by default;
set `UIPC_BENCHMARK_TIMERS=1` for a separate diagnostic run.

Start with example 53 using `--resolution 8 --headless 30` for a small procedural
cloth workload. The parent repository owns the versioned workloads and
[comparison protocol](https://github.com/spiriMirror/libuipc/blob/main/docs/development/testing_and_benchmarks.md).
Compare versions on the same machine and settings; hardware is measurement
metadata, with no prescribed GPU model or universal frame-time limit.

## Install (uv recommended)

Install base dependencies (without `pyuipc`):

```bash
uv sync
```

### pyuipc from PyPI

```bash
uv sync --group pypi
```

> **Note:** The PyPI version of `pyuipc` only supports CUDA 12.8. If you need a different CUDA version, use the "Build from source" method below.

### pyuipc from source

Build `pyuipc` following the [Libuipc documentation](https://spirimirror.github.io/libuipc-doc/build_install/), then install the wheel:

```bash
uv pip install pyuipc-<version>.whl
```

### Differentiable examples

Install a build of `pyuipc` with differentiable CUDA support. In the same
environment, install the additional dependencies and check the backend:

```bash
python -m pip install -r examples/backward/requirements.txt
python examples/backward/0_check_libuipc/main.py
```

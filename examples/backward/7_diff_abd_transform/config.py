"""Options used by the native physical-layout example."""

from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example_runtime import parser


def parse_options(return_parser=False):
    cli = parser(
        "Optimize initial x/z translations of a physical mesh layout.",
        frames=200,
        dt=0.03,
        inner=10,
    )
    cli.set_defaults(lr=0.01, newton_tol=1e-10)
    cli.add_argument("--layout", "--exp_name", "--scene_name", dest="layout", default="cube")
    cli.add_argument("--mesh-dir", type=Path, help="Override the bundled layout directory")
    cli.add_argument(
        "--reference-object", help="Reference footprint object; auto-selected if omitted"
    )
    cli.add_argument("--ground", "--ground_y_value", type=float, default=-1.1)
    cli.add_argument("--sample-every", "--optim_frame_interval", type=int, default=10)
    cli.add_argument("--offset-frame", "--offset_frame", type=int, default=0)
    cli.add_argument("--rho", type=float, default=1000.0)
    cli.add_argument("--phys_optim", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--gui_flag", dest="gui", action="store_true", help=argparse.SUPPRESS)
    for old, dest, kind in [
        ("--gpu_id", "gpu", int),
        ("--time_step", "dt", float),
        ("--end_frame", "frames", int),
        ("--phys_lr", "lr", float),
        ("--total_opt_epoch", "inner_iterations", int),
        ("--total_random_attempt", "epochs", int),
        ("--phys_result_folder", "output", Path),
    ]:
        cli.add_argument(
            old, dest=dest, type=kind, default=argparse.SUPPRESS, help=argparse.SUPPRESS
        )
    if return_parser:
        return cli
    args = cli.parse_args()
    return args, str(vars(args))

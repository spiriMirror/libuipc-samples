"""Run real example entry points in isolated processes and retain all evidence."""

from pathlib import Path
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time

from example_runtime import OUTPUT_ROOT, ROOT, fd_error_ratio, fd_stable_pair, reserve_run_directory
from validate_case import check_options, validation_options

VALIDATE_CASE = ROOT / "validate_case.py"

CORE = [
    "0_check_libuipc/main.py",
    "1_diff_bunny_bump/main.py",
    "2_diff_neo_hookean_shell/main.py",
    "3_diff_bunny_ground_friction/main.py",
    "4_diff_bunny_box_friction/main.py",
    "5_diff_discrete_shell_bending/main.py",
    "6_diff_Qs/main.py",
    "7_diff_abd_transform/main.py",
]
CORE_VARIANTS = {"6_diff_Qs/main.py": "two"}
ADDITIONAL = [
    f"{folder.name}/main.py"
    for folder in sorted(
        (path.parent for path in ROOT.glob("*/opt.json")), key=lambda p: int(p.name.split("_", 1)[0])
    )
]


def verified_fd_groups(checks, status, design_size, sampled_directions):
    """Verify the two selected probes for every direction against the measured rows."""
    if not checks or not status or status.get("passed") is not True or not status.get("groups"):
        return False
    expected = design_size if design_size <= 8 else sampled_directions
    if len(status["groups"]) != expected:
        return False
    first = 0
    for direction, group in enumerate(status["groups"]):
        indices = group["probe_indices"]
        end = first + len(indices)
        rows = checks[first:end]
        if (group["passed"] is not True or group["direction"] != direction
                or (design_size <= 8 and (group.get("kind"), group.get("axis")) != ("coordinate", direction))
                or indices != list(range(first, end)) or end > len(checks)
                or any(row["direction"] != direction or not math.isfinite(row["relative_step"])
                       or row["relative_step"] <= 0 for row in rows)):
            return False
        selected = [row for row in rows if row.get("used_for_validation") is True]
        if len(selected) != 2:
            return False
        for row in selected:
            if (row["passed"] is not True
                    or not all(math.isfinite(row[key]) for key in ("analytic", "fd", "absolute_error", "tolerance"))
                    or row["absolute_error"] != abs(row["analytic"] - row["fd"])
                    or row["absolute_error"] > row["tolerance"]):
                return False
        # Restrict acceptance to the marked pair but keep all trial step sizes
        # so an intervening unselected probe still breaks adjacency.
        pair = fd_stable_pair([dict(row, passed=row.get("used_for_validation") is True) for row in rows])
        if pair is None or [rows[i]["relative_step"] for i in pair] != group["accepted_steps"]:
            return False
        first = end
    return first == len(checks)


def add_result_evidence(report, result):
    """Keep the child exit status and independently inspect its result file."""
    data = json.loads(result.read_text(encoding="utf-8"))
    for key in (
        "initial_loss",
        "final_loss",
        "objective_diagnostics",
        "forward_evaluations",
        "backward_evaluations",
    ):
        report[key] = data.get(key)
    checks = data.get("finite_differences")
    status = data.get("finite_difference_status")
    report["fd_passed"] = (
        status["passed"]
        if status
        else all(item["passed"] for item in checks) if checks else None
    )
    report["fd_checks"] = len(checks) if checks else 0
    measured = [row for row in (checks or []) if row.get("fd") is not None]
    validated = [row for row in measured if row.get("used_for_validation", row["passed"])]
    for key, rows in (("max_fd_error_over_tolerance", measured),
                      ("max_validated_fd_error_over_tolerance", validated)):
        report[key] = max(
            (fd_error_ratio(row["absolute_error"], row["tolerance"]) for row in rows),
            default=None,
        )
    report["fd_step_pairs"] = status["groups"] if status else None
    report["frames"] = data.get("frames")
    report["dt"] = data.get("dt")
    report["parameter_count"] = len(data.get("design", []))
    report["gui_actions"] = data.get("metadata", {}).get("gui_actions")
    if not isinstance(data.get("final_loss"), (int, float)) or not math.isfinite(data["final_loss"]):
        raise ValueError("Missing or nonfinite final loss in results.json")
    if report["fd_requested"]:
        report["fd_passed"] = False
        if not verified_fd_groups(checks, status, report["parameter_count"],
                                  data.get("configuration", {}).get("fd_directions", 3)):
            raise ValueError("Requested finite-difference check has no valid passing probe pair for each direction")
        report["fd_passed"] = True
    if report["gui_smoke"] and (
        report["gui_actions"] != ["run", "reset", "optimize"]
        or not (result.parent / "viewer.png").is_file()
    ):
        raise ValueError("Requested GUI smoke check did not produce its actions and screenshot")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--suite", choices=["core", "baselines", "layouts", "all"], default="all")
    parser.add_argument("--case", action="append", help="Include paths containing this substring")
    validation_options(parser)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    check_options(args, parser)
    paths = []
    if args.suite in ("core", "all"):
        for path in CORE:
            paths.append((ROOT / path, None))
            if path in CORE_VARIANTS:
                paths.append((ROOT / path, CORE_VARIANTS[path]))
    if args.suite in ("baselines", "all"):
        paths.extend((ROOT / path, None) for path in ADDITIONAL)
    layouts = {}
    if args.suite == "layouts":
        for folder in sorted((ROOT / "7_diff_abd_transform/data/layer_layout").iterdir()):
            if folder.is_dir() and list(folder.glob("*.obj")):
                layouts[folder] = folder.name
                paths.append((folder, None))
    if args.case:
        paths = [(path, variant) for path, variant in paths
                 if any(part in str(path) for part in args.case)]
    if not paths:
        raise ValueError("No examples match the requested suite/case filters")
    run = reserve_run_directory(
        args.output, OUTPUT_ROOT / ("validation-" + time.strftime("%Y%m%d-%H%M%S"))
    )
    reports = []
    for path, variant in paths:
        layout = layouts.get(path)
        name = (
            ("layout-" + layout)
            if layout
            else path.parent.name + ("-" + variant if variant else "")
        )
        entry = ROOT / "7_diff_abd_transform/main.py" if layout else path
        directory = run / name
        gui_smoke = args.gui_smoke and name != "0_check_libuipc"
        command = [
            sys.executable,
            str(VALIDATE_CASE),
            str(entry),
            "--epochs",
            str(args.epochs),
            "--inner-iterations",
            str(args.inner_iterations),
            "--output",
            str(directory),
        ]
        for key in ("frames", "gpu", "dt", "fd_atol", "fd_rtol", "fd_max_probes",
                    "fd_directions", "optimizer", "search_radius"):
            if (value := getattr(args, key)) is not None:
                command.extend(("--" + key.replace("_", "-"), str(value)))
        if args.fd_steps is not None:
            command.extend(("--fd-steps", *map(str, args.fd_steps)))
        if gui_smoke:
            command.append("--gui-smoke")
        if variant:
            command.extend(["--variant", variant])
        if layout:
            command.extend(["--layout", layout])
        if args.fd and name != "0_check_libuipc":
            command.append("--fd")
            if (layout or name == "7_diff_abd_transform") and not args.gui_smoke:
                # AABB min/max and contact symmetry make the initial point
                # nonsmooth. Keep the authored initial design and check the
                # state reached by the real optimizer, reported explicitly.
                command.append("--fd-after-first-step")
        start = time.perf_counter()
        with (run / f"{name}.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command,
                cwd=run,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt",
            )
            timed_out = False
            try:
                code = process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                code = -1
        report = dict(
            case=str(path.relative_to(ROOT)) + (f" --variant {variant}" if variant else ""),
            exit_code=code,
            timeout=timed_out,
            seconds=time.perf_counter() - start,
            fd_requested="--fd" in command,
            frames_override=args.frames,
            gui_smoke=gui_smoke,
        )
        result = directory / "results.json"
        try:
            add_result_evidence(report, result)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            report["validation_error"] = str(error)
        reports.append(report)
        (run / "summary.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(json.dumps(report), flush=True)
    return int(any(row["exit_code"] != 0 or "validation_error" in row for row in reports))


if __name__ == "__main__":
    raise SystemExit(main())

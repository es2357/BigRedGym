"""Run all four Go2 gain sweeps sequentially and label their generated plots.

Usage:
    uv run --frozen --extra gpu scripts/mega_sweep.py
    uv run --frozen scripts/mega_sweep.py --dry-run

Images are saved beside old_sweeps in scripts/updated_sweeps, for example
displacement_mean_kp20_kd0_5.png. Each child uses the current version of
measure_gains_responses.py and a separate working directory.
"""

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


ROOT_DIR = Path(__file__).resolve().parents[1]
SWEEP_SCRIPT = ROOT_DIR / "scripts" / "measure_gains_responses.py"


@dataclass(frozen=True)
class Policy:
    label: str
    experiment: str
    run: str
    checkpoint: int


POLICIES = (
    Policy("kp20_kd0_5", "go2_osc", "go2_osc_kp20_kd0_5", 2025),
    Policy("kp20_kd1_5", "go2_osc_kp20_kd1_5", "Dec13_19-45-23_go2_osc", 2000),
    Policy("kp30_kd4", "go2_osc_kp30_kd4", "Dec14_02-42-38_go2_osc", 2000),
    Policy("kp40_kd3", "go2_osc_kp40_kd3", "Dec13_22-43-05_go2_osc", 2000),
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("mujoco", "vsim"), default="mujoco")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--num_kp", type=int, default=26)
    parser.add_argument("--num_kd", type=int, default=26)
    parser.add_argument("--min_kp", type=float, default=0.0)
    parser.add_argument("--max_kp", type=float, default=50.0)
    parser.add_argument("--min_kd", type=float, default=0.0)
    parser.add_argument("--max_kd", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        type=Path,
        default=ROOT_DIR / "scripts" / "updated_sweeps",
        help="Destination for labeled PNGs (default: scripts/updated_sweeps)",
    )
    parser.add_argument(
        "--dry-run",
        "--dry_run",
        dest="dry_run",
        action="store_true",
        help="Check all policy paths and print commands without running sweeps",
    )
    args = parser.parse_args(argv)
    if min(args.num_envs, args.num_kp, args.num_kd) < 1:
        parser.error("num_envs, num_kp, and num_kd must be positive")
    for name in ("kp", "kd"):
        low, high = getattr(args, f"min_{name}"), getattr(args, f"max_{name}")
        if not math.isfinite(low) or not math.isfinite(high) or not 0 <= low <= high:
            parser.error(f"{name} bounds must be finite and satisfy 0 <= min <= max")
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def validate_policies():
    missing = []
    if not SWEEP_SCRIPT.is_file():
        missing.append(str(SWEEP_SCRIPT))
    for policy in POLICIES:
        run = ROOT_DIR / "logs" / policy.experiment / policy.run
        model = run / f"model_{policy.checkpoint}.pt"
        if not model.is_file():
            missing.append(str(model))
        manifests = (
            run / "files" / "gym" / "envs" / "__init__.py",
            run / "files" / "original_cfg" / "gym" / "envs" / "__init__.py",
        )
        if not any(manifest.is_file() for manifest in manifests):
            missing.append(f"saved configuration for {run}")
    if missing:
        raise FileNotFoundError("Missing sweep inputs:\n  " + "\n  ".join(missing))


def build_command(policy, args):
    return [
        sys.executable,
        str(SWEEP_SCRIPT),
        "--task",
        "go2_osc",
        "--experiment_name",
        policy.experiment,
        "--load_run",
        policy.run,
        "--checkpoint",
        str(policy.checkpoint),
        "--original_cfg",
        "--headless",
        "--device",
        args.device,
        "--backend",
        args.backend,
        "--num_envs",
        str(args.num_envs),
        "--num_kp",
        str(args.num_kp),
        "--num_kd",
        str(args.num_kd),
        "--min_kp",
        str(args.min_kp),
        "--max_kp",
        str(args.max_kp),
        "--min_kd",
        str(args.min_kd),
        "--max_kd",
        str(args.max_kd),
        "--seed",
        str(args.seed),
    ]


def run_policy(policy, args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=f".{policy.label}-", dir=args.output_dir))
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(ROOT_DIR) + (os.pathsep + pythonpath if pythonpath else "")

    try:
        subprocess.run(build_command(policy, args), cwd=work_dir, env=env, check=True)
        images = sorted(work_dir.glob("*.png"))
        if not images:
            raise RuntimeError(f"{policy.label} finished without generating any PNGs")

        saved = []
        for image in images:
            destination = args.output_dir / f"{image.stem}_{policy.label}.png"
            image.replace(destination)
            saved.append(destination)
    except BaseException:
        print(f"Partial output retained in {work_dir}", file=sys.stderr, flush=True)
        raise
    else:
        shutil.rmtree(work_dir)

    print(f"Saved {len(saved)} plots for {policy.label}", flush=True)
    return saved


def main(argv=None):
    args = parse_args(argv)
    try:
        validate_policies()
        print(f"Output folder: {args.output_dir}", flush=True)
        print(
            f"Each sweep: {args.num_kp} x {args.num_kd} gain pairs, "
            f"{args.num_envs} robots, device={args.device}, seed={args.seed}",
            flush=True,
        )
        for index, policy in enumerate(POLICIES, start=1):
            print(
                f"\n[{index}/{len(POLICIES)}] {policy.label} "
                f"(checkpoint {policy.checkpoint})",
                flush=True,
            )
            print(shlex.join(build_command(policy, args)), flush=True)
            if not args.dry_run:
                run_policy(policy, args)
        if not args.dry_run:
            print(f"\nAll four sweeps finished. Plots: {args.output_dir}", flush=True)
    except KeyboardInterrupt:
        print("\nMega sweep interrupted.", file=sys.stderr)
        return 130
    except subprocess.CalledProcessError as error:
        print(
            f"Sweep failed with exit code {error.returncode}; stopping the batch.",
            file=sys.stderr,
        )
        return error.returncode if error.returncode > 0 else 1
    except (OSError, RuntimeError) as error:
        print(f"Mega sweep failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Evaluate the effect of changing P and D gains (stiffness and damping) on a policy

import argparse
import random
import sys
import time

import torch
import matplotlib.pyplot as plt

from gym.utils.helpers import set_seed
from gym.utils.task_registry import task_registry


def get_measure_args(argv=None):
    parser = argparse.ArgumentParser(description="Measure a Go2 policy's response to changing stiffness and damping")
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--min_kp", type=float, default=0.0)
    parser.add_argument("--max_kp", type=float, default=50.0)
    parser.add_argument("--min_kd", type=float, default=0.0)
    parser.add_argument("--max_kd", type=float, default=5.0)
    parser.add_argument("--num_kp", type=int, default=25)
    parser.add_argument("--num_kd", type=int, default=50)
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Checkpoint root under logs/ (default: task config value)",
    )
    parser.add_argument(
        "--load_run",
        type=str,
        default=None,
        help="Run directory name under logs/<experiment_name>/ (default: latest)",
    )
    parser.add_argument(
        "--checkpoint",
        type=int,
        default=-1,
        help="Model iteration index (default: latest)",
    )
    parser.add_argument(
        "--original_cfg",
        action="store_true",
        help="Load environment and runner configs saved with the selected run.",
    )
    parser.add_argument("--headless", action="store_true", default=False)
    parser.add_argument(
        "--backend",
        type=str,
        default="mujoco",
        choices=["mujoco", "vsim"],
        help="Physics backend (vsim is CUDA-only; start via "
        "`uv run --env-file .env.vsim ...`)",
    )
    return parser.parse_args(argv)


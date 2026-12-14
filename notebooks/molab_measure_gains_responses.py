# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo"]
#
# [tool.marimo.runtime]
# # Run this like a normal notebook: top to bottom, one cell at a time. "lazy"
# # turns marimo's reactive execution off, so editing a parameter only marks the
# # cells below it stale instead of instantly re-firing them -- which matters a
# # lot when the cell below clones a repo or launches a training run.
# on_cell_change = "lazy"
# ///
"""QGym cloud training as a marimo notebook (runs on MoLab).

The marimo port of ``notebooks/colab_train.ipynb``: clone/refresh the repo,
install the locked GPU dependency graph with uv, train, then download the
checkpoints as a zip.

    uv run marimo edit notebooks/molab_train.py     # local
    # MoLab: upload this file to molab.marimo.io, pick a GPU runtime, run.

Only marimo itself is imported here; the repo and its dependencies live in a
separate uv environment driven through subprocess, exactly as in the Colab
notebook. Disconnect the runtime when you are done or it keeps burning compute.

How to use it: run the cells in order. Parameters live in their own cell above
each step -- edit the constants, run that cell, then run the step below it. A
step that fails raises, so a red cell means stop and read the log rather than
carry on. Nothing runs on its own, and nothing re-runs behind your back.
"""

import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import re
    import subprocess
    import textwrap
    import zipfile
    from pathlib import Path
    import io

    import marimo as mo

    return Path, mo, os, re, subprocess, textwrap, zipfile


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Sweeping gains responses in the Cloud!

    | Section | Does |
    |---|---|
    | 1 Setup | Clones/Updates the repo and installs the locked GPU deps with `uv`. You will also need to upload some model data |
    | 2 Sweep | Runs `scripts/measure_gains_responses.py`, streaming the log below the cell |
    | 3 Download | Download the plots that were generated |

    For each cell below, run it using **Shift + Enter**, or hit the small yellow play button on the top right.
    """)
    return


@app.cell
def _(Path, os):
    # --- environment ---------------------------------------------------------
    WORK = Path(os.environ.get("QGYM_WORKDIR") or Path.home() / "qgym")
    REPO = WORK / "QGym"
    WARP_CACHE = WORK / "warp_cache"
    WARP_CACHE.mkdir(parents=True, exist_ok=True)

    # uv installs to ~/.local/bin; keep the compiled warp kernels across runs.
    os.environ["PATH"] = f"{Path.home() / '.local/bin'}:{os.environ['PATH']}"
    os.environ["WARP_CACHE_PATH"] = str(WARP_CACHE)
    os.environ["MPLBACKEND"] = "Agg"

    # MoLab runs this notebook inside its own uv venv on Python 3.13 and exports
    # VIRTUAL_ENV / UV_* / PYTHON*. Inherited, those hijack interpreter selection
    # for the repo ("resolved to Python 3.13.11, incompatible with ==3.11.*"), so
    # the repo's uv commands get a scrubbed environment pinned to 3.11.
    _shadowing = (
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONEXECUTABLE",
    )
    ENV = {
        k: v
        for k, v in os.environ.items()
        if k not in _shadowing and not (k.startswith("UV_") and k != "UV_CACHE_DIR")
    }
    ENV["UV_PYTHON"] = "3.11"

    print(f"work dir : {WORK}")
    print(f"repo     : {REPO}")
    return ENV, REPO, WORK


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 1 Setup

    Here we clone the repository from [GitHub](https://github.com/LampLighterLab/BigRedGym). Notice that we
    must specify the branch as `main`, along with the repository itself, so we can clone the right one. In the future,
    you should substitute the URL for your fork and whatever branch you are developing policies on.
    """)
    return


@app.cell
def _():
    # --- edit, run this cell, then run the next one --------------------------
    BRANCH = "feature/gait-sweep"
    REPO_URL = "https://github.com/es2357/BigRedGym"
    return BRANCH, REPO_URL


@app.cell
def _(BRANCH, ENV, REPO, REPO_URL, subprocess, textwrap):
    _script = textwrap.dedent(f"""
        set -euo pipefail

        command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

        if [ -d {REPO}/.git ]; then
            git -C {REPO} fetch origin {BRANCH}
            git -C {REPO} checkout {BRANCH}
            git -C {REPO} pull --ff-only
        else
            git clone --branch {BRANCH} {REPO_URL} {REPO}
        fi

        cd {REPO}
        uv python install 3.11          # pyproject pins requires-python == 3.11.*
        # --extra gpu pulls mujoco-warp (CUDA); --no-dev skips pytest/ruff/marimo.
        uv sync --frozen --extra gpu --no-dev
    """)
    # check=True: this ensures that the environment was built properly, so we know we're good to proceed.
    subprocess.run(["bash", "-c", _script], check=True, env=ENV)
    print("\nsetup done")
    return


@app.cell
def _(ENV, REPO, subprocess):
    # Sanity check: imports resolve and the GPU is visible. If `cuda` is False,
    # make sure that you are using the right GPU runtime. If you have questions
    # on this, please post on ED.
    _check = (
        "import torch, mujoco, mujoco_warp; "
        "print('torch', torch.__version__, '| mujoco', mujoco.__version__, "
        "'| cuda', torch.cuda.is_available(), "
        "'|', torch.cuda.get_device_name(0) "
        "if torch.cuda.is_available() else 'NO GPU')"
    )
    subprocess.run(
        [
            "uv", "run", "--frozen", "--extra", "gpu", "--no-dev",
            "python", "-c", _check,
        ],
        cwd=REPO,
        env=ENV,
        check=True,
    )
    return


@app.cell
def _(REPO, mo, os):
    # Define the task & upload a trained model
    # Make sure this is the "Date..._" folder zipped up, with the same name
    # Or whatever folder is inside the task's log folder
    TASK = "go2trot"  # go2trot | mini_cheetah | humanoid | pendulum ...
    EXPERIMENT_NAME = ""  # blank -> the task's default
    ORIGINAL_CFG = True

    if not EXPERIMENT_NAME.strip():
        EXPERIMENT_NAME = TASK

    # Create logs folder if it doesn't exist
    if not os.path.isdir(REPO / "logs"):
        os.mkdir(REPO / "logs")
    if not os.path.isdir(REPO / "logs" / EXPERIMENT_NAME):
        os.mkdir(REPO / "logs" / EXPERIMENT_NAME)

    file_button = mo.ui.file(kind="button", filetypes=[".zip"], multiple=False)
    mo.vstack([file_button])

    return (TASK, EXPERIMENT_NAME, ORIGINAL_CFG, file_button)


@app.cell
def _(REPO, mo, zipfile, os, io, file_button, TASK, EXPERIMENT_NAME):
    # Unzip the file
    with zipfile.ZipFile(io.BytesIO(file_button.contents()), 'r') as zip_ref:
        zip_ref.extractall(REPO / "logs" / EXPERIMENT_NAME)

    # Confirm that the data is in the right place
    print("Repo folder:")
    print(os.listdir(REPO))
    print("Logs folder:")
    print(os.listdir(REPO / "logs"))
    print("Task folder:")
    print(os.listdir(REPO / "logs" / EXPERIMENT_NAME))


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 2 Sweep

    Here, as this is running on GPU, we use `MuJoCo-Warp`, which makes use of the parallel
    nature of the GPU that the server comes with, in this case an RTX Blackwell 6000, with over 96 GB of VRAM!

    Below, we specify the task that we actually want to sweep. Notice we have to specify
    the task *and* the device to train on.
    """)
    return


@app.cell
def _():
    # --- edit, run this cell, then **run the next one** --------------------------
    # TASK moved to the model upload cell
    DEVICE = "cuda:0"  # specifies which GPU to use - do not edit this line unless you know what this means!
    NUM_ENVS = 16  # we specify multiples of 2 to compensate for the hardware.
    MIN_KP = 0
    MAX_KP = 50
    MIN_KD = 0
    MAX_KD = 5
    NUM_KP = 25
    NUM_KD = 50
    SPEED = 1.5
    return (
        DEVICE,
        MIN_KP,
        MAX_KP,
        MIN_KD,
        MAX_KD,
        NUM_KP,
        NUM_KD,
        SPEED,
        NUM_ENVS,
    )


@app.cell
def _(
        DEVICE,
        ENV,
        EXPERIMENT_NAME,
        MIN_KP,
        MAX_KP,
        MIN_KD,
        MAX_KD,
        NUM_KP,
        NUM_KD,
        SPEED,
        NUM_ENVS,
        REPO,
        TASK,
        ORIGINAL_CFG,
        subprocess,
):
    # --- run this cell to train the policy! notice the outputs, what do you think they mean? --------------------------
    _cmd = ["uv", "run", "--frozen", "--extra", "gpu", "--no-dev"]
    _cmd += ["scripts/measure_gains_responses.py"]
    _cmd += ["--task", TASK, "--device", DEVICE, "--headless"]
    _cmd += ["--num_envs", str(int(NUM_ENVS))]
    _cmd += ["--min_kp", str(float(MIN_KP))]
    _cmd += ["--max_kp", str(float(MAX_KP))]
    _cmd += ["--min_kd", str(float(MIN_KD))]
    _cmd += ["--max_kd", str(float(MAX_KD))]
    _cmd += ["--num_kp", str(int(NUM_KP))]
    _cmd += ["--num_kd", str(int(NUM_KD))]
    _cmd += ["--speed", str(float(SPEED))]
    if EXPERIMENT_NAME.strip():
        _cmd += ["--experiment_name", EXPERIMENT_NAME.strip()]
    if ORIGINAL_CFG:
        _cmd += ["--original_cfg"]

    # Force the ENV to not buffer outputs from Python, so we can see them live
    ENV["PYTHONUNBUFFERED"] = "1"

    print(" ".join(_cmd), "\n", flush=True)
    # Streamed line by line rather than captured, so the log appears while
    # training runs instead of all at once at the end.
    _proc = subprocess.Popen(
        _cmd,
        cwd=REPO,
        env=ENV,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    for _line in _proc.stdout:
        print(_line, end="")
    if _proc.wait() != 0:
        raise RuntimeError(f"Sweep exited with code {_proc.returncode}")
    print("\nSweep finished!")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3 Download generated plots
    """)
    return


@app.cell
def _(REPO,
      mo, ):
    def read_file(filename):
        with open(REPO / filename, "rb") as file:
            return file.read()

    disp_means_button = mo.download(
        data=lambda: read_file("displacement_mean.png"),
        filename=f"displacement_mean.png",
        mimetype="image/png", label="Download displacement products means plot"
    )

    disp_stds_button = mo.download(
        data=lambda: read_file("displacement_std.png"),
        filename=f"displacement_std.png",
        mimetype="image/png", label="Download displacement products stds plot"
    )

    upright_means_button = mo.download(
        data=lambda: read_file("upright_mean.png"),
        filename=f"upright_mean.png",
        mimetype="image/png", label="Download upright products means plot"
    )

    upright_stds_button = mo.download(
        data=lambda: read_file("upright_std.png"),
        filename=f"upright_std.png",
        mimetype="image/png", label="Download upright products stds plot"
    )

    sum_forward_reward_means_button = mo.download(
        data=lambda: read_file("sum_forward_reward_mean.png"),
        filename=f"sum_forward_reward_mean.png",
        mimetype="image/png", label="Download sum forward reward means plot"
    )

    sum_forward_reward_stds_button = mo.download(
        data=lambda: read_file("sum_forward_reward_std.png"),
        filename=f"sum_forward_reward_std.png",
        mimetype="image/png", label="Download sum forward reward stds plot"
    )

    final_gait_means_button = mo.download(
        data=lambda: read_file("final_gait_distribution.png"),
        filename=f"final_gait_distribution.png",
        mimetype="image/png", label="Download final gait distribution plot"
    )

    final_gait_duration_means_button = mo.download(
        data=lambda: read_file("final_gait_duration_mean.png"),
        filename=f"final_gait_duration_mean.png",
        mimetype="image/png", label="Download final gait duration means plot"
    )

    final_gait_duration_stds_button = mo.download(
        data=lambda: read_file("final_gait_duration_std.png"),
        filename=f"final_gait_duration_std.png",
        mimetype="image/png", label="Download final gait duration stds plot"
    )

    points_gaits_distributions_button = mo.download(
        data=lambda: read_file("points_gait_distributions.png"),
        filename=f"points_gait_distributions.png",
        mimetype="image/png", label="Download points gait distributions plot"
    )

    mo.vstack([disp_means_button, disp_stds_button, upright_means_button, upright_stds_button,
               sum_forward_reward_means_button, sum_forward_reward_stds_button,
               final_gait_means_button, final_gait_duration_means_button, final_gait_duration_stds_button,
               points_gaits_distributions_button])
    return


if __name__ == "__main__":
    app.run()

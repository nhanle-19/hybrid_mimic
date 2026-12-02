"""Launch training from the repository root without importing Isaac Sim here."""

import argparse
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
GAIN_OPTION = "env.actions.wbc_force.controller.learned_posture_gains"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Launch single- or multi-GPU RSL-RL training from the repository root.",
        usage="%(prog)s [--num_gpus N] [--freeze_pd] [training arguments...]",
        allow_abbrev=False,
        epilog=(
            "All other arguments are passed to scripts/rsl_rl/train.py, including --task, "
            "--motion_dir, --num_envs (per GPU), --headless, --logger, and Hydra overrides. "
            "Use python scripts/rsl_rl/train.py --help for the full training options. "
            "CUDA_VISIBLE_DEVICES selects physical GPUs; when unset, use GPUs 0 through N-1. "
            "Writable caches are configured under the repository's .cache directory."
        ),
    )
    parser.add_argument("--num_gpus", type=int, default=1, help="Number of GPU workers (default: 1).")
    parser.add_argument(
        "--freeze_pd", action="store_true",
        help="Disable learned FORCE posture gains; hold configured Kp/Kd (defaults: 225/30).",
    )
    args, training_args = parser.parse_known_args(argv)
    if args.num_gpus < 1:
        parser.error("--num_gpus must be at least 1")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        parser.error("Run python train.py directly; this launcher starts torchrun itself")
    if args.num_gpus == 1 and "--distributed" in training_args:
        parser.error("--distributed requires --num_gpus greater than 1")

    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", ",".join(str(i) for i in range(args.num_gpus)))
    visible_devices = [device.strip() for device in env["CUDA_VISIBLE_DEVICES"].split(",") if device.strip()]
    if "-1" in visible_devices or len(visible_devices) < args.num_gpus:
        parser.error("CUDA_VISIBLE_DEVICES must expose at least --num_gpus GPUs")

    if args.freeze_pd:
        if any(arg.lstrip("+~").split("=", 1)[0] == GAIN_OPTION for arg in training_args):
            parser.error(f"Use either --freeze_pd or {GAIN_OPTION}=..., not both")
        training_args.append(f"{GAIN_OPTION}=false")

    command = [sys.executable]
    if args.num_gpus > 1:
        command += [
            "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
            f"--nproc_per_node={args.num_gpus}",
        ]
        if "--distributed" not in training_args:
            training_args.append("--distributed")
    command += [str(REPO_ROOT / "scripts/rsl_rl/train.py"), *training_args]

    # Set these before the new Python process imports simulator dependencies.
    env["PYTHONNOUSERSITE"] = "1"
    env["XDG_CACHE_HOME"] = str(REPO_ROOT / ".cache")
    env["WARP_CACHE_PATH"] = str(Path(env["XDG_CACHE_HOME"]) / "warp/1.5.0")
    Path(env["WARP_CACHE_PATH"]).mkdir(parents=True, exist_ok=True)
    os.chdir(REPO_ROOT)
    os.execvpe(sys.executable, command, env)


if __name__ == "__main__":
    main()

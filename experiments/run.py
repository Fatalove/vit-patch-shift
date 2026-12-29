"""Run one stage of the five-model, three-seed CIFAR-10 experiment."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JOBS = [(f"M{i}", seed) for group in ((0, 1, 2), (3, 4)) for seed in (42, 43, 44) for i in group]


def commands(stage):
    if stage == "probe":
        yield ["scripts/probe.py"]
        yield ["scripts/padding.py"]
        return
    for model, seed in JOBS:
        key = f"{model}_s{seed}"
        fit = f"runs/fit/{key}"
        if stage == "fit":
            yield [
                "train_eval.py",
                "fit",
                "--model",
                model,
                "--seed",
                str(seed),
                "--epochs",
                "30",
                "--batch",
                "64",
                "--lr",
                "0.0005",
                "--download",
                "--out",
                fit,
            ]
        else:
            yield ["train_eval.py", "test", "--fit", fit, "--out", f"runs/test/{key}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test", "probe"))
    parser.add_argument("--dry-run", action="store_true", help="list commands only")
    args = parser.parse_args()
    for cmd in commands(args.stage):
        print("python", *cmd, flush=True)
        if not args.dry_run:
            subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()

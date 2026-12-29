"""Compute the tables and figures from fresh experiments or archived predictions."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from run import JOBS, ROOT


def collect(runs):
    """Group the training and test files into the same format as the archive."""
    data = runs / "records"
    data.mkdir(exist_ok=True)
    arrays, history, models = {}, [], []
    for model, seed in JOBS:
        key = f"{model}_s{seed}"
        fit, test = runs / "fit" / key, runs / "test" / key
        a, b = (
            json.loads((path / "summary.json").read_text(encoding="utf8")) for path in (fit, test)
        )
        if a["checkpoint_sha256"] != b["checkpoint_sha256"]:
            raise ValueError(f"Validation/test weights differ for {key}")
        for record in (a, b):
            if (record["model"], record["seed"]) != (model, seed):
                raise ValueError(f"Incorrect run in {key}")
        models.append(dict(model=model, params=a["params"], MAC=a["mac_per_image"]))
        history.append(pd.read_csv(fit / "history.csv").assign(model=model, seed=seed))
        for split, path in (("val", fit), ("test", test)):
            with np.load(path / "predictions.npz", allow_pickle=False) as rec:
                for field in ("ids", "labels"):
                    np.testing.assert_array_equal(
                        arrays.setdefault(split + field, rec[field]), rec[field]
                    )
                arrays[split + key] = rec["pred"]
    np.savez_compressed(data / "evidence.npz", **arrays)
    pd.concat(history).to_csv(data / "history.csv", index=False, float_format="%.10g")
    pd.DataFrame(models).drop_duplicates().to_csv(data / "models.csv", index=False)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="use saved records instead of runs/")
    args = parser.parse_args()
    if args.archive:
        data = args.archive.resolve()
        bundled = ROOT.parent / "reproduce"
        if data == (bundled / "data").resolve():
            sys.path.insert(0, str(bundled))
            from reproduce import verify_archive

            verify_archive(data)
    else:
        data = collect(ROOT / "runs")
    required = (
        "evidence.npz",
        "history.csv",
        "models.csv",
        "probe.csv",
        "padding.csv",
        "token_errors.npz",
    )
    missing = [name for name in required if not (data / name).is_file()]
    if missing:
        parser.error(f"Missing records in {data}: {', '.join(missing)}")
    out = ROOT / "outputs" / ("archive" if args.archive else "experiment")
    for script in ("analyze.py", "figures.py"):
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), str(data), str(out)],
            check=True,
            cwd=ROOT,
        )
    print(f"Tables and figures: {out}")


if __name__ == "__main__":
    main()

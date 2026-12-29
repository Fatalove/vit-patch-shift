"""Numerical check of the paper's results. Depends only on NumPy."""
import csv
import hashlib
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
SEEDS = (42, 43, 44)
MODELS = ("M0", "M1", "M2", "M3", "M4")


def verify_archive(directory):
    """Fail before computing metrics on missing, corrupted or mixed records."""
    manifest = json.loads((DATA.parent / "checksums.json").read_text(encoding="utf-8"))
    for filename, expected in manifest.items():
        path = directory / filename
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Missing or changed archive file: {filename}")


def round_half_up(x):
    return Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def check_predictions(data):
    scores = []
    changes = []
    paired = []
    flow = np.zeros((3, 3), dtype=int)
    for model in MODELS:
        runs = []
        for seed in SEEDS:
            val = data[f"val{model}_s{seed}"]
            pred = data[f"test{model}_s{seed}"]
            if val.shape != (5000, 33) or pred.shape != (10000, 33):
                raise ValueError(f"Bad prediction shape for {model}, seed {seed}")
            y = data["testlabels"][:, None]
            clean, small = pred[:, :1], pred[:, 1:13]
            runs.append(
                [
                    (val[:, 0] == data["vallabels"]).mean(),
                    (clean == y).mean(),
                    (small == y).mean(),
                    (small == clean).mean(),
                ]
            )

            # Compare the same image and direction at offsets of 3 and 4 pixels.
            a, b = pred[:, 9:13], pred[:, 13:17]
            changes.append(
                [(b == y).mean(0) - (a == y).mean(0), (b == clean).mean(0) - (a == clean).mean(0)]
            )
            if model == "M2":
                m1 = data[f"testM1_s{seed}"]
                both = ((clean == y) & (m1[:, :1] == y)).ravel()
                for q in (m1[:, 1:13], small):
                    hits = (q == y)[both]
                    paired.append([hits.mean(), hits.all(axis=1).mean()])

                # On clean errors, states are original error, correct, other error.
                old = np.where(a == clean, 0, np.where(a == y, 1, 2))
                new = np.where(b == clean, 0, np.where(b == y, 1, 2))
                idx = (3 * old + new)[np.broadcast_to(clean != y, a.shape)]
                flow += np.bincount(idx, minlength=9).reshape(3, 3)
        scores.append(runs)

    scores = 100 * np.array(scores)
    mean = scores.mean(1)
    # Round once after aggregation. M1 consistency is exactly 71.615%.
    mean = mean.round(10)
    np.testing.assert_allclose(
        mean,
        [
            [75.85, 74.66, 71.50, 75.67],
            [70.09, 68.84, 65.24, 71.62],
            [72.46, 70.87, 67.58, 73.48],
            [77.17, 76.22, 73.45, 77.45],
            [75.79, 74.92, 71.82, 77.04],
        ],
        atol=0.005001,
        rtol=0,
    )
    print("Table 1 (%)    Val    Test    Shift   Consistency    Drop (pp)")
    for model, (val, test, shift, cons) in zip(MODELS, mean):
        print(
            f"{model:12} {val:6.2f} {test:7.2f} {shift:8.2f} {round_half_up(cons):>10} {test-shift:12.2f}"
        )

    gain = 100 * np.diff(np.array(paired).reshape(3, 2, 2), axis=1).mean((0, 1))
    np.testing.assert_allclose(gain, [1.78, 4.05], atol=0.005)
    print("M2 - M1 on shared correct images (pp), mean / all:", gain.round(2))
    acc, cons = np.array(changes).transpose(1, 0, 2)
    groups = np.count_nonzero((acc.mean(1) < 0) & (cons.mean(1) > 0))
    directions = np.count_nonzero((acc < 0) & (cons > 0))
    np.testing.assert_equal([groups, directions], [15, 56])
    print(
        f"3 -> 4 px, accuracy down and consistency up: {groups}/15 runs, {directions}/60 directions"
    )
    np.testing.assert_equal(flow[1, 0], 3746)
    np.testing.assert_equal(flow[0, 1], 1778)
    parts = 100 * (flow[1:, 0] - flow[0, 1:]) / (len(SEEDS) * 10000 * 4)
    np.testing.assert_allclose(parts, [1.64, 0.97])
    print(f"M2 repeated error (pp): {parts.sum():.2f} = {parts[0]:.2f} + {parts[1]:.2f}")


def check_probes():
    for name, models, fields, expected in [
        (
            "probe",
            MODELS,
            ["actual", "move_position", "ideal_tokens", "joint"],
            [
                [18.50, 0, 18.50, 0],
                [23.25, 0, 23.25, 0],
                [22.78, 11.25, 21.22, 0],
                [18.94, 12.44, 18.94, 12.44],
                [21.83, 15.03, 21.36, 12.86],
            ],
        ),
        (
            "padding",
            ("M3", "M4"),
            ["move_position", "joint", "clean_change"],
            [[0, 0, 17.22], [11.06, 0, 14.89]],
        ),
    ]:
        with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        values = np.array(
            [[[float(r[k]) for k in fields] for r in rows if r["model"] == m] for m in models]
        )
        np.testing.assert_equal(values.shape[1], 12)
        np.testing.assert_allclose(values.mean(1), expected, atol=0.005)
        print(f"{name} (%), {' / '.join(fields)}")
        for model, row in zip(models, values.mean(1)):
            print(model, *[f"{x:.2f}" for x in row])


if __name__ == "__main__":
    verify_archive(DATA)
    with np.load(DATA / "evidence.npz", allow_pickle=False) as archive:
        check_predictions(dict(archive))
    check_probes()
    print("PASS")

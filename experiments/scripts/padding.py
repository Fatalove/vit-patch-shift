"""Validation only. Change only DWConv padding on in-memory copies. Compare each to its own clean baseline."""
import csv, hashlib, json, sys
from pathlib import Path
import torch
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from vit.models import TinyViT
from vit.protocol import offsets, translate
from vit.experiment import dataset

torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
from run import JOBS

jobs = [f"{model}_s{seed}" for model, seed in JOBS]
fits = root / "runs/fit"
res = root / "runs/records"
res.mkdir(parents=True, exist_ok=True)
ids = np.load(fits / "M0_s42/split.npz")["val"][:300]
data = dataset(root / "data", True, False, False)
assert np.array_equal(np.bincount(np.array(data.targets)[ids]), [30] * 10)
x = torch.stack([data[int(i)][0] for i in ids])
rows = []


@torch.inference_mode()
def run(key):
    path = fits / key / "best.pt"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == json.loads((fits / key / "summary.json").read_text(encoding="utf8"))["checkpoint_sha256"]
    )
    net = TinyViT(key[:2]).eval()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    def read(z):
        return net.head(net.norm(net.blocks(z)).mean(1))

    e = net.tokens(x)
    original = read(e + net.pos)
    for block in net.blocks:
        block.mix.padding_mode = "circular"
    clean = read(e + net.pos)
    for mode, direction, d, dy, dx in offsets():
        if mode != "circular" or d != 4:
            continue

        def roll(z):
            return z.reshape(-1, 8, 8, 128).roll((dy // 4, dx // 4), (1, 2)).flatten(1, 2)

        joint = read(roll(e + net.pos))
        moved = read(net.tokens(translate(x, mode, dy, dx)) + roll(net.pos))

        def rate(z):
            return 100 * int((clean.argmax(1) != z.argmax(1)).sum()) / len(ids)

        rows.append(
            dict(
                model=key[:2],
                seed=int(key[-2:]),
                direction=direction,
                joint=rate(joint),
                move_position=rate(moved),
                clean_change=rate(original),
                max_joint_logit_diff=float((joint - clean).abs().max()),
            )
        )
        assert rows[-1]["max_joint_logit_diff"] < 1e-4


for key in sorted(jobs):
    if key[:2] in ("M3", "M4"):
        run(key)
with (res / "padding.csv").open("w", encoding="utf8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
print("Validation padding check", len(rows))

"""Only the first 300 validation cases. Never construct or infer on the test set."""
from pathlib import Path
import sys, json, hashlib, csv
import numpy as np
import torch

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
np.save(res / "example.npy", data.data[ids[0]])
rows = []
maps = {}


@torch.inference_mode()
def probe(key):
    path = fits / key
    assert (
        hashlib.sha256((path / "best.pt").read_bytes()).hexdigest()
        == json.loads((fits / key / "summary.json").read_text(encoding="utf8"))["checkpoint_sha256"]
    )
    net = TinyViT(key[:2]).eval()
    net.load_state_dict(torch.load(path / "best.pt", map_location="cpu", weights_only=True))

    def read(z):
        return net.head(net.norm(net.blocks(z)).mean(1))

    ref = np.load(path / "predictions.npz")
    assert np.array_equal(ref["ids"][: len(x)], ids)
    e = net.tokens(x)
    raw = read(e + net.pos)
    clean = raw.argmax(1)
    assert np.array_equal(clean.numpy(), ref["pred"][: len(x), 0])
    for j, (mode, direction, d, dy, dx) in enumerate(offsets()):
        if mode != "circular" or d != 4:
            continue

        def roll(z):
            return z.reshape(-1, 8, 8, 128).roll((dy // 4, dx // 4), (1, 2)).flatten(1, 2)

        t = net.tokens(translate(x, mode, dy, dx))
        u = roll(e)
        r = roll(net.pos)
        logits = [read(z) for z in (t + net.pos, t + r, u + net.pos, u + r)]
        preds = torch.stack([a.argmax(1) for a in logits], 1)
        mismatch = int((preds[:, 0].numpy() != ref["pred"][: len(x), j]).sum())
        if mismatch:
            print(
                f"Warning: {key}: {mismatch} saved validation predictions differ for {direction}",
                file=sys.stderr,
            )
        delta = (t - u).norm(dim=2)
        maps[key + "_" + direction] = (delta / (u.norm(dim=2) + 1e-9)).reshape(-1, 8, 8).numpy()
        row = dict(
            model=key[:2],
            seed=int(key[-2:]),
            direction=direction,
            n=len(ids),
            mismatch=mismatch,
            changed_tokens=float((delta > 1e-5).float().sum(1).mean()),
            max_joint_logit_diff=float((raw - logits[3]).abs().max()),
        )
        for k, l in enumerate(["actual", "move_position", "ideal_tokens", "joint"]):
            row[l] = float((preds[:, k] != clean).sum()) * 100 / len(x)
        row["actual_vs_ideal"] = float((preds[:, 0] != preds[:, 2]).sum()) * 100 / len(x)
        rows.append(row)
        if key[:2] in ("M0", "M1", "M3"):
            assert delta.max() < 1e-5
        if key[:2] in ("M0", "M1", "M2"):
            assert row["max_joint_logit_diff"] < 0.001


for key in sorted(jobs):
    probe(key)
    print(key, rows[-1], flush=True)
np.savez_compressed(res / "token_errors.npz", ids=ids, **maps)
with (res / "probe.csv").open("w", encoding="utf8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)

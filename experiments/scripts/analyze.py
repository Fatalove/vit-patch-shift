"""Report statistics on a fixed 5 x 3 design with paired predictions."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vit.protocol import offsets, metrics

data_dir = Path(sys.argv[1])
res = Path(sys.argv[2]) / "tables"
res.mkdir(parents=True, exist_ok=True)


def save(df, name):
    df.to_csv(res / (name + ".csv"), index=False, float_format="%.10g")


models = [f"M{i}" for i in range(5)]
seeds = [42, 43, 44]
keys = [f"{model}_s{seed}" for model in models for seed in seeds]
with np.load(data_dir / "evidence.npz", allow_pickle=False) as archive:
    z = dict(archive)
conditions = []
for split, n in (("val", 5000), ("test", 10000)):
    for key in keys:
        model, seed = key.split("_s")
        pred = z[split + key]
        if pred.shape != (n, 33):
            raise ValueError(f"Unexpected {split} predictions for {key}")
        for j, (mode, direction, delta, dy, dx) in enumerate(offsets()):
            conditions.append(
                dict(
                    column=j,
                    mode=mode,
                    direction=direction,
                    delta=delta,
                    dy=dy,
                    dx=dx,
                    **metrics(z[split + "labels"], pred[:, 0], pred[:, j]),
                    model=model,
                    seed=int(seed),
                    split=split,
                )
            )
save(pd.DataFrame(conditions), "conditions")
rows = []
cohorts = []
for split in ("val", "test"):
    y = z[split + "labels"][:, None]
    for s in seeds:
        data = [z[f"{split}{m}_s{s}"] for m in models]
        both = (data[1][:, :1] == y) & (data[2][:, :1] == y)
        for m, p in zip(models, data):
            clean = p[:, :1]
            ok = clean == y
            for mode, start in [("circular", 1), ("mean_pad", 17)]:
                for dist, sl in [("1-3", slice(start, start + 12))] + [
                    (str(d + 1), slice(start + 4 * d, start + 4 * d + 4)) for d in range(4)
                ]:
                    q = p[:, sl]
                    hit = q == y
                    eq = q == clean

                    def pct(a):
                        return a.mean() * 100

                    loss = pct(ok & ~hit)
                    gain = pct(~ok & hit)
                    other = pct(~ok & ~hit & ~eq)
                    assert (
                        abs(loss + gain + other + pct(eq) - 100) < 1e-8
                        and abs(loss - gain - pct(ok) + pct(hit)) < 1e-8
                    )
                    rows.append(
                        dict(
                            split=split,
                            model=m,
                            seed=s,
                            mode=mode,
                            dist=dist,
                            clean=pct(ok),
                            acc=pct(hit),
                            cons=pct(eq),
                            drop=loss - gain,
                            loss=loss,
                            gain=gain,
                            other=other,
                            keep_right=pct(ok & hit),
                            keep_wrong=pct(~ok & eq),
                            all_right=pct(ok & hit.all(1, keepdims=True)),
                            all_same=pct(eq.all(1)),
                        )
                    )
                    if m in ("M1", "M2"):
                        cohorts.append(
                            dict(
                                split=split,
                                model=m,
                                seed=s,
                                mode=mode,
                                dist=dist,
                                both=both.sum(),
                                retain=pct(hit[both.ravel()]),
                                retain_all=pct(hit[both.ravel()].all(1)),
                            )
                        )


def report(df, keys, name):
    save(df, name)
    agg = df.groupby(keys).agg({k: ["mean", "std"] for k in df if k not in keys + ["seed"]})
    agg.columns = ["_".join(a) for a in agg.columns]
    save(agg.reset_index(), name + "_summary")


def paired(df, contrasts, name):
    idx = ["split", "mode", "dist", "seed"]
    v = {k: d.drop(columns="model").set_index(idx).sort_index() for k, d in df.groupby("model")}
    pairs = pd.concat(
        [sum(coef * v[m] for m, coef in C.items()).assign(pair=key) for key, C in contrasts.items()]
    )
    report(pairs.reset_index(), idx[:-1] + ["pair"], name)


df = pd.DataFrame(rows)
co = pd.DataFrame(cohorts)
C = {
    f"M{i}-M{j}": {models[i]: 1, models[j]: -1}
    for i, j in [(2, 1), (1, 0), (2, 0), (3, 0), (4, 0), (4, 2), (4, 3), (3, 2)]
}
C["interaction"] = dict(M4=1, M3=-1, M2=-1, M0=1)
report(df, ["split", "mode", "dist", "model"], "metrics")
paired(df, C, "pairs")
report(co, ["split", "mode", "dist", "model"], "cohort")
paired(co, {"M2-M1": C["M2-M1"]}, "cohort_pair")
d = df[df.dist == "4"].set_index(["split", "model", "mode", "seed"]).drop(columns="dist") - df[
    df.dist == "3"
].set_index(["split", "model", "mode", "seed"]).drop(columns="dist")
report(d.reset_index(), ["split", "model", "mode"], "step34")
h = pd.read_csv(data_dir / "history.csv")
curves = h.groupby(["model", "epoch"]).agg(
    {k: ["mean", "std"] for k in h if k not in ["model", "epoch", "seed"]}
)
curves.columns = ["_".join(k) for k in curves.columns]
save(curves.reset_index(), "trajectory_summary")
probe = pd.read_csv(data_dir / "probe.csv")
assert len(probe) == 60
report(
    probe.groupby(["model", "seed"]).mean(numeric_only=True).reset_index(), ["model"], "mechanism"
)
pad = pd.read_csv(data_dir / "padding.csv")
assert len(pad) == 24
report(
    pad.groupby(["model", "seed"]).mean(numeric_only=True).reset_index(), ["model"], "padding_seed"
)

# Pair identical image, direction and seed, then restrict to clean errors for the transition matrix.
directions = [o[1] for o in list(offsets())[9:13]]
details, flows = [], []
for key in keys:
    model, seed = key.split("_s")
    y = z["testlabels"][:, None]
    p = z["test" + key]
    clean, a, b = p[:, :1], p[:, 9:13], p[:, 13:17]
    for j, direction in enumerate(directions):
        da = 100 * ((b == y)[:, j].mean() - (a == y)[:, j].mean())
        dc = 100 * ((b == clean)[:, j].mean() - (a == clean)[:, j].mean())
        details.append(
            dict(
                model=model,
                seed=int(seed),
                direction=direction,
                acc_pp=da,
                consistency_pp=dc,
                both=int(da < 0 and dc > 0),
            )
        )
    if model == "M2":

        def state(q):
            return np.where(q == clean, 0, np.where(q == y, 1, 2))

        ix = (3 * state(a) + state(b))[np.broadcast_to(clean != y, a.shape)]
        flows.append(np.bincount(ix, minlength=9).reshape(3, 3))
save(pd.DataFrame(details), "direction34")
labels = ["original_error", "correct", "other_error"]


def flow_table(matrix, seed):
    return pd.DataFrame(matrix, columns=labels).assign(seed=seed, from_3px=labels)[
        ["seed", "from_3px"] + labels
    ]


transition = sum(flows)
save(
    pd.concat([flow_table(t, s) for s, t in zip(seeds, flows)] + [flow_table(transition, "all")]),
    "M2_transition",
)
n = 4 * len(z["testlabels"]) * len(seeds)
delta = 100 * (transition.sum(0) - transition.sum(1)) / n
component = 100 * (transition[1:, 0] - transition[0, 1:]) / n
save(
    pd.DataFrame(
        [
            dict(
                pairs=n,
                clean_errors=transition.sum(),
                W_pp=delta[0],
                G_pp=delta[1],
                from_correct_pp=component[0],
                from_other_pp=component[1],
            )
        ]
    ),
    "M2_flow",
)


# Export all numeric columns for tables 1, 2 and 3, including unrounded standard deviations.
def result(name):
    return pd.read_csv(res / (name + ".csv"))


base = result("metrics_summary").query('mode=="circular" and dist=="1-3"').set_index("model")
t1 = pd.read_csv(data_dir / "models.csv").set_index("model")
for split, fields in [("val", ["clean"]), ("test", ["clean", "acc", "cons", "drop"])]:
    for field in fields:
        for stat in ["mean", "std"]:
            t1[f"{split}_{field}_{stat}"] = base[base.split == split][field + "_" + stat]
save(t1.reset_index(), "table1")
mech = result("mechanism_summary").set_index("model")
save(
    mech[["actual_mean", "move_position_mean", "ideal_tokens_mean", "joint_mean"]].reset_index(),
    "table2",
)
cols = ["move_position_mean", "move_position_std", "joint_mean", "joint_std"]
t3 = pd.concat(
    [
        mech.loc[["M3", "M4"], cols].assign(padding="zero"),
        result("padding_seed_summary").set_index("model").assign(padding="circular"),
    ]
)
save(
    t3.reset_index().sort_values(["model", "padding"], ascending=[True, False])[
        ["model", "padding"] + cols + ["clean_change_mean", "clean_change_std"]
    ],
    "table3",
)
print(
    f"{len(h)} epochs, {len(conditions)} conditions, {len(probe)} probes, {len(pad)} padding controls"
)
print("Test Top-1 (%):", t1.test_clean_mean.round(2).to_dict())
print(
    "M2 net repeat-error change (pp):",
    round(delta[0], 3),
    "=",
    round(component[0], 3),
    "+",
    round(component[1], 3),
)
print("M2 transitions, rows=3px, columns=4px, original error / correct / other error:")
print(transition)

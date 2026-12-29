"""Make all paper figures from the bundled statistics. Dimensions in inches."""
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[1]
import sys

data_dir = Path(sys.argv[1])
r = Path(sys.argv[2]) / "tables"
figdir = Path(sys.argv[2]) / "figures"
figdir.mkdir(exist_ok=True)
from matplotlib import font_manager

font_manager.fontManager.addfont(str(root / "fonts/FigureHan.ttf"))


def read(f):
    return pd.read_csv(r / (f + ".csv"))


ink = "#203349"
blue = "#2368a1"
teal = "#008579"
orange = "#d56627"
purple = "#8454a0"
grid = "#dce3e7"
colors = [ink, orange, blue, teal, purple]
styles = ["--", "-", "-", "-", (0, (4, 2, 1, 2))]
marks = ["s", "^", "o", "D", "v"]
ms = ["M" + str(i) for i in range(5)]
mpl.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Figure Han Subset"],
        "font.size": 8.5,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8494a0",
        "axes.linewidth": 0.55,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "legend.frameon": False,
        "lines.linewidth": 1.35,
        "lines.markersize": 4,
        "axes.titlesize": 9.4,
        "axes.titlepad": 5,
        "axes.axisbelow": True,
        "grid.color": grid,
        "grid.linewidth": 0.6,
    }
)


def end(name):
    plt.savefig(
        figdir / (name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.025,
        metadata={"CreationDate": None},
    )
    plt.close()


def key(fig, a, n=5):
    handles = [
        Line2D([], [], ls=styles[i], marker=marks[i], color=c, label=ms[i])
        for i, c in enumerate(colors)
    ]
    fig.legend(
        handles=handles,
        ncol=n,
        loc="upper center",
        bbox_to_anchor=(0.5, a),
        columnspacing=1.45,
        handlelength=2,
        handletextpad=0.4,
    )


def draw(a, x, y, i, **kw):
    a.plot(
        x,
        y,
        color=colors[i],
        marker=marks[i],
        ls=styles[i],
        markeredgewidth=0.35,
        markeredgecolor="white",
        **kw,
    )
    a.grid(axis="y")


def patch_example():
    # A fresh local run can use its own image. No CIFAR-10 image is redistributed.
    sample = data_dir / "example.npy"
    if sample.exists():
        return np.load(sample, allow_pickle=False)
    yy, xx = np.indices((32, 32))
    image = np.full((32, 32, 3), [39, 74, 113], dtype=np.uint8)
    image[(xx - 16) ** 2 + (yy - 16) ** 2 <= 10**2] = [67, 164, 156]
    image[(abs(xx - yy) < 3) & (xx > 4) & (xx < 28)] = [219, 104, 57]
    return image


im = patch_example()
fig, axs = plt.subplots(1, 3, figsize=(3.32, 1.13), gridspec_kw=dict(wspace=0.10))
for a, d, txt in zip(axs, [0, 3, 4], ["原图", "右移 3 像素", "右移 4 像素"]):
    a.imshow(np.roll(im, d, 1), interpolation="nearest")
    for j in range(4, 32, 4):
        a.axvline(j - 0.5, c="white", lw=0.42, alpha=0.84)
        a.axhline(j - 0.5, c="white", lw=0.42, alpha=0.84)
    a.add_patch(Rectangle((11.5 + d, 11.5), 4, 4, fc="none", ec="#ffe03b", lw=1.3))
    a.set_title(txt, fontsize=8)
    a.axis("off")
end("grid")
# Diagram in points. The highlighted input is the lower right pixel in a patch.
fig = plt.figure(figsize=(6.85, 2.49))
a = fig.add_axes([0, 0, 1, 1], xlim=(0, 493), ylim=(0, 179))
a.axis("off")


def label(x, y, t, sz=8.5, c=ink, **kw):
    a.text(x, y, t, fontsize=sz, ha="center", va="center", color=c, **kw)


def rect(x, y, w, h, fc, ec="none", lw=0.7):
    a.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=lw))


def arrow(x1, x2, y):
    a.add_patch(
        FancyArrowPatch(
            (x1, y),
            (x2, y),
            arrowstyle="-|>",
            mutation_scale=8,
            lw=0.85,
            color=ink,
            shrinkA=0,
            shrinkB=0,
        )
    )


for x, w, head, desc, c in [
    (0, 58, "输入图像", "32 × 32 × 3", ink),
    (73, 79, "可选预卷积", "3 × 3 + GELU", blue),
    (167, 78, "分块投影", "核与步长均为 4", ink),
    (260, 62, "加绝对位置", "64 × 128", ink),
    (337, 76, "编码器 × 4", "注意力 + FFN", teal),
    (428, 65, "归一化与池化", "线性分类", ink),
]:
    rect(x, 142, w, 36, "#f3f6f9" if c == ink else ("#e3f0fa" if c == blue else "#dcf3ef"), c)
    label(x + w / 2, 166, head, 8.25, c)
    label(x + w / 2, 152, desc, 7.65, c)
    if x:
        arrow(x - 14, x - 1, 160)
label(105, 126, "(a)  预卷积在图块右下角可读到的像素", 9.2, blue)
for xc, scope, c in [(53, "M1   块内", orange), (157, "M2 / M4   整图", blue)]:
    for i in range(8):
        for j in range(8):
            fill = "#edf1f5"
            if i in (2, 3, 4) and j in (2, 3, 4):
                fill = c if max(i, j) <= 3 else ("#b4d8f2" if xc > 60 else "#ffffff")
            rect(xc - 36 + 9 * i, 30 + 9 * (7 - j), 9, 9, fill, "white", 0.45)
            if xc == 53 and max(i, j) == 4 and min(i, j) >= 2:
                label(xc - 31.5 + 9 * i, 34.5 + 9 * (7 - j), "0", 6.6, orange)
    rect(xc - 36, 30, 72, 72, "none", ink, 0.6)
    a.plot([xc, xc], [30, 102], c=ink, lw=0.9)
    a.plot([xc - 36, xc + 36], [66, 66], c=ink, lw=0.9)
    rect(xc - 18, 57, 27, 27, "none", c, 1.35)
    label(xc, 110, scope, 8.2, c)
    label(xc, 16, "4 个块内 + 5 个零" if xc == 53 else "4 个块内 + 5 个邻块", 8.2, c)
a.plot([214, 214], [6, 133], color=grid, lw=1)
label(356, 126, "(b)  编码器的前馈分支", 9.2, teal)
for x, w, t, c in [
    (226, 46, "升维", ink),
    (292, 82, "逐通道卷积", teal),
    (394, 42, "GELU", ink),
    (452, 40, "降维", ink),
]:
    rect(x, 68, w, 27, "#dcf3ef" if c == teal else "#f3f6f9", c)
    label(x + w / 2, 81.5, t, 8.4, c)
    if x > 226:
        arrow(prev + 1, x - 1, 81.5)
    prev = x + w
a.plot([282, 282, 384, 384], [82, 105, 105, 82], color=ink, ls="--", lw=0.8)
label(333, 112, "M0 / M1 / M2", 7.9)
label(333, 58, "M3 / M4", 8.2, teal)
label(250, 58, "128 → 256", 7.7)
label(469, 58, "256 → 128", 7.7)
label(356, 35, "将 64 个词元还原为 8 × 8 网格", 8.4)
label(356, 18, "各通道独立读取 3 × 3 邻域，再展平回序列", 8.4)
end("architecture")
h = read("trajectory_summary")
f, axes = plt.subplots(1, 2, figsize=(7.25, 1.98), gridspec_kw={"wspace": 0.2})
for a, field, title in zip(
    axes, ["train_acc_pct", "val_acc_pct"], ["(a)  训练准确率 (%)", "(b)  验证准确率 (%)"]
):
    for i, m in enumerate(ms):
        sub = h[h.model == m]
        draw(a, sub.epoch, sub[field + "_mean"], i, markevery=(i + 1, 6), ms=3.8)
    a.set_xticks([1, 5, 10, 15, 20, 25, 30])
    a.set_xlim(0.7, 30.3)
    a.set_xlabel("训练轮次")
    a.set_title(title)
    a.set_ylim((28, 101) if a == axes[0] else (37, 79))
key(f, 1.18)
end("curves")
pairs = (
    read("pairs")
    .query('pair=="M2-M1" and split=="test" and mode=="circular" and dist=="1-3"')
    .sort_values("seed")
)
co = (
    read("cohort_pair")
    .query('split=="test" and mode=="circular" and dist=="1-3"')
    .sort_values("seed")
)
v = np.vstack([pairs.clean, pairs.cons, pairs["drop"], co.retain, co.retain_all])
f, a = plt.subplots(figsize=(3, 1.88))
a.axvline(0, color=ink, lw=0.8)
a.axhline(2.5, color=grid, lw=0.8)
for j in range(5):
    a.plot([min(v[j]), max(v[j])], [j, j], c="#99a8b5", lw=1.4)
for i, c in enumerate([blue, orange, teal]):
    a.scatter(
        v[:, i],
        np.arange(5) + 0.11 * (i - 1),
        s=25,
        c=c,
        edgecolor="white",
        lw=0.4,
        marker=["o", "^", "s"][i],
        label=str(i + 42),
        zorder=5,
    )
a.set_yticks(range(5), ["原图准确率", "一致率", "准确率降幅", "平均保留率", "全部保留率"])
a.set_ylim(4.5, -0.5)
a.set_xlim(-1.4, 7.4)
a.set_xticks([-1, 0, 1, 2, 3, 4, 5, 6, 7])
a.grid(axis="x")
a.set_xlabel("M2 减 M1（百分点）")
a.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.55, 0.96), columnspacing=1, handletextpad=0)
end("paired")
f, axes = plt.subplots(1, 4, figsize=(7.85, 1.76), gridspec_kw={"wspace": 0.34})
t = read("metrics_summary").query('split=="test" and dist!="1-3"')
for j, a in enumerate(axes):
    mode = ["circular", "mean_pad"][j // 2]
    a.set_title(
        "(" + chr(97 + j) + ") " + ["循环", "填充"][j // 2] + ["准确率", "一致率"][j % 2], fontsize=9.1
    )
    a.set_xticks([1, 2, 3, 4])
    a.set_xlim(0.8, 4.2)
    a.set_xlabel("位移（像素）")
    a.set_ylim((55, 77) if j % 2 == 0 else (63, 83))
    for i, m in enumerate(ms):
        sub = t[(t["mode"] == mode) & (t.model == m)].sort_values("dist")
        draw(a, [1, 2, 3, 4], sub[["acc_mean", "cons_mean"][j % 2]], i, ms=4)
key(f, 1.24)
end("shifts")
s = read("step34_summary").query('split=="test" and mode=="circular"').sort_values("model")
f, a = plt.subplots(figsize=(3.5, 1.85))
x = np.arange(5)
a.axhline(0, lw=0.7, c=ink)
for j, (col, c, title) in enumerate(
    [("keep_right", teal, "保持正确"), ("keep_wrong", orange, "保持同一错误"), ("acc", blue, "准确率")]
):
    a.bar(x + (j - 1) * 0.25, s[col + "_mean"], 0.23, color=c, label=title)
a.set_xticks(x, ms)
a.set_yticks([-2, -1, 0, 1, 2, 3, 4])
a.set_ylabel("变化量（百分点）")
a.grid(axis="y")
a.legend(
    ncol=3,
    bbox_to_anchor=(0.5, 1),
    loc="lower center",
    columnspacing=1,
    handlelength=1,
    handletextpad=0.45,
    fontsize=8,
)
end("rebound")
e = np.load(data_dir / "token_errors.npz")
cmap = LinearSegmentedColormap.from_list("err", ["#f2f6f8", "#94c9d3", "#10558a"])
f, axs = plt.subplots(1, 5, figsize=(7.75, 1.45), gridspec_kw={"wspace": 0.18})
for a, m in zip(axs, ms):
    mat = np.mean([e[f"{m}_s{i}_right"] for i in (42, 43, 44)], (0, 1))
    p = a.pcolormesh(
        np.arange(9),
        np.arange(9),
        mat,
        edgecolors="white",
        linewidth=0.35,
        cmap=cmap,
        vmin=0,
        vmax=0.8,
    )
    a.set_title(m, color=colors[int(m[-1])], weight="bold")
    a.set_aspect(1)
    a.invert_yaxis()
    a.set_xticks(np.arange(8) + 0.5, range(1, 9))
    a.tick_params(length=0, labelsize=7)
    a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(False)
f.colorbar(p, ax=axs, pad=0.02, aspect=14, fraction=0.034, ticks=[0, 0.2, 0.4, 0.6, 0.8])
end("tokens")

"""Report figures from results/tables/*.csv into report/fig/*.pdf."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import cfg

OUT = cfg.ROOT / "report" / "fig"
INK, GREY = "#141414", "#8a8a86"
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "lines.linewidth": 0.8,
        "savefig.bbox": "tight",
    }
)


def pareto(t: pd.DataFrame) -> None:
    from .tex import NAMES

    nudge = {
        "smolvlm": (-4, 4, "right"),
        "qwen20vl": (4, 4, "left"),
        "qwen25vl": (-5, 2, "right"),
        "doctr": (5, -2, "left"),
    }
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    ax.scatter(t["thru"], t["f1"], s=14, color=INK, zorder=3)
    for e, r in t.iterrows():
        dx, dy, ha = nudge.get(str(e), (4, 2, "left"))
        ax.annotate(NAMES[str(e)], (r["thru"], r["f1"]), fontsize=7, xytext=(dx, dy), textcoords="offset points", ha=ha)
    front = t.sort_values("thru", ascending=False)
    front = front[front["f1"] >= front["f1"].cummax()]
    ax.plot(front["thru"], front["f1"], color=GREY, ls="--", zorder=2)
    ax.set(xscale="log", xlabel="pages per second (log)", ylabel="$F_1$ on damaged pages", ylim=(0, 0.8))
    fig.savefig(OUT / "pareto.pdf")


def heat(d: pd.DataFrame) -> None:
    m = d.pivot_table(index="engine", columns=["category", "occlusion_type"], values="dcost")
    fig, ax = plt.subplots(figsize=(6.6, 2.2))
    ax.imshow(m.to_numpy(), cmap="Greys", aspect="auto")
    ax.set_xticks(range(m.shape[1]), [f"{c[1]}\n{c[0]}" for c in m.columns], fontsize=6, rotation=0)
    ax.set_yticks(range(m.shape[0]), m.index)
    for (i, j), v in pd.DataFrame(m.to_numpy()).stack().items():
        ax.text(
            j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if v > m.to_numpy().max() / 2 else INK
        )
    ax.spines[:].set_visible(False)
    fig.savefig(OUT / "dcost_heat.pdf")


def slopes(t: pd.DataFrame) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.3))
    for e, r in t.iterrows():
        a.plot([0, 1], [r["f1_cln"], r["f1_pair"]], color=INK, marker="o", ms=3)
        a.annotate(str(e), (1, r["f1_pair"]), fontsize=7, xytext=(4, 0), textcoords="offset points", va="center")
        b.plot([r["rcov"], r["rvis"]], [e, e], color=GREY)
        b.scatter([r["rcov"]], [e], s=12, color=INK, zorder=3, label="covered" if e == t.index[0] else None)
        b.scatter(
            [r["rvis"]],
            [e],
            s=12,
            facecolor="white",
            edgecolor=INK,
            zorder=3,
            label="visible" if e == t.index[0] else None,
        )
    a.set(xticks=[0, 1], xticklabels=["clean", "damaged"], ylabel="F1", xlim=(-0.2, 1.4))
    b.set(xlabel="word recall")
    b.legend(frameon=False, fontsize=7)
    fig.savefig(OUT / "slopes.pdf")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(cfg.TABLES / "overall.csv", index_col="engine")
    pareto(t)
    if "dcost" in t:
        heat(pd.read_csv(cfg.TABLES / "dcost_by_type.csv"))
        slopes(t)
    print(f"figures in {OUT}")

"""Draw only from audited tables, simulator observations and saved predictions."""

import argparse
import math

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image

from .audit import ROOT, EVIDENCE, ORIGINAL
from .metrics import FAILURES, REGIONS

INK = "#172F40"
GREEN = "#087C77"
BLUE = "#3669A5"
PINK = "#AC4277"
AMBER = "#BD592F"
LIGHT = "#DAE5EA"
GRAY = "#536A79"
NAMES = dict(
    zip(
        ORIGINAL,
        ("Baseline-37", "Baseline-50", "Broader-26", "Broader-50"),
        strict=True,
    )
)
NAMES.update(mean="Mean", joint="Joint 7", centroid="Centroids", full="Full ridge")
for i in (1, 2, 3):
    NAMES["random" + str(i)] = f"Random {i}"
    NAMES["targeted" + str(i)] = f"Targeted {i}"
for name in ("baseline-50", "broader-50"):
    for n in (2000, 10000):
        NAMES[f"act-{name}-{n}"] = f"ACT {NAMES[name]} {n // 1000}k"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.edgecolor": LIGHT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "grid.color": LIGHT,
        "grid.linewidth": 0.65,
        "svg.fonttype": "path",
        "svg.hashsalt": "cup-v1",
    }
)
PALETTE = [BLUE, "#19466F", "#36A194", "#08645E"]


def save(fig, out, name):
    for ext in ("svg", "png"):
        fig.savefig(
            out / f"{name}.{ext}",
            dpi=260,
            bbox_inches="tight",
            pad_inches=0.07,
            facecolor="white",
            metadata={"Date": None} if ext == "svg" else None,
        )
    plt.close(fig)


def pipeline(out):
    fig, ax = plt.subplots(figsize=(7.2, 2.08))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, w, t, color):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                0.29,
                boxstyle="round,pad=0.006,rounding_size=.018",
                facecolor=color + "0D",
                edgecolor=color,
                linewidth=1,
            )
        )
        ax.text(
            x + w / 2,
            y + 0.145,
            t,
            ha="center",
            va="center",
            color=color,
            fontsize=8.5,
            weight="bold",
        )

    def arrow(x, y, x2, y2):
        ax.annotate(
            "", (x2, y2), (x, y), arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.15)
        )

    ax.text(
        0.5,
        1.03,
        "Record demonstrations   →   Verify coverage   →   Review earlier failures   →   Choose starts",
        color=INK,
        weight="bold",
        fontsize=8.2,
        ha="center",
        va="bottom",
    )
    box(0.01, 0.34, 0.17, "Broader-26\nshared set", INK)
    box(0.25, 0.59, 0.215, "Random\n24 accepted", BLUE)
    box(0.25, 0.09, 0.215, "Targeted\n24 accepted", GREEN)
    box(0.535, 0.59, 0.165, "Ridge fit\n50 demos", BLUE)
    box(0.535, 0.09, 0.165, "Ridge fit\n50 demos", GREEN)
    box(0.77, 0.34, 0.22, "Paired outcomes\n100 frozen starts", INK)
    for y in (0.735, 0.235):
        arrow(0.18, 0.485, 0.245, y)
        arrow(0.47, y, 0.53, y)
        arrow(0.703, y, 0.765, 0.485)
    ax.text(
        0.35,
        0.005,
        "Targeting uses training counts only",
        fontsize=8,
        ha="center",
        color=GRAY,
    )
    ax.text(0.88, 0.73, "Frozen test set", fontsize=8, ha="center", color=GRAY)
    save(fig, out, "pipeline")


def distribution(tables, out):
    spatial = pd.read_csv(tables / "spatial.csv").set_index("dataset")
    training = pd.read_csv(tables / "training.csv")
    occ = pd.read_csv(tables / "occupancy.csv")
    labels = list(spatial.index)
    from .metrics import coverage

    fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.1))
    for j, k in enumerate(ORIGINAL):
        x = training[training.dataset == k][["bx", "by", "px", "py"]].to_numpy()
        m, _ = coverage(x)
        for i, counts in enumerate(m):
            ax = axes[i, j]
            cells = counts.reshape(2, 2)
            ax.imshow(
                cells >= 2,
                cmap=mpl.colors.ListedColormap(["#F8CFB3", "#C8E7E3"]),
                vmin=0,
                vmax=1,
                origin="lower",
            )
            if i == 0:
                ax.set_title(NAMES[k], loc="center")
            if j == 0:
                ax.set_ylabel(
                    ["Blue cup", "Pink cup"][i], color=[BLUE, PINK][i], weight="bold"
                )
            for (y, xcell), v in np.ndenumerate(cells):
                ax.text(xcell, y, v, va="center", ha="center", size=12)
            ax.set(xticks=[], yticks=[])
            ax.axhline(0.5, color="white", lw=2)
            ax.axvline(0.5, color="white", lw=2)
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    save(fig, out, "marginal")
    cols = 5 if len(labels) == 10 else (3 if len(labels) % 3 == 0 else 4)
    rows = math.ceil(len(labels) / cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(8.9 if cols == 5 else 7.3, rows * 2.15), squeeze=False
    )
    colors = LinearSegmentedColormap.from_list(
        "joint", ["#ECF2F4", "#ADD9CF", GREEN, "#114657"]
    )
    for ax, k in zip(axes.flat, labels):
        a = (
            occ[occ.dataset == k]
            .pivot(index="blue", columns="pink", values="count")
            .loc[list(REGIONS), list(REGIONS)]
            .to_numpy()
        )
        ax.imshow(a, cmap=colors, vmin=0, vmax=9)
        ax.set_title(NAMES[k], loc="center")
        ax.set(
            xticks=range(4), yticks=range(4), xticklabels=REGIONS, yticklabels=REGIONS
        )
        ax.tick_params(labelsize=8)
        for (i, j), value in np.ndenumerate(a):
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                color="white" if value >= 6 else INK,
                size=8.8,
            )
    for ax in list(axes.flat)[len(labels) :]:
        ax.axis("off")
    fig.supylabel("Blue start cell", x=-0.004, fontsize=9, color=BLUE)
    fig.supxlabel("Pink start cell", fontsize=9, color=PINK)
    fig.tight_layout(pad=0.4, h_pad=1, w_pad=0.6)
    save(fig, out, "joint")
    fig, ax = plt.subplots(figsize=(7.05, 1.95 + 0.1 * len(labels)))
    y = np.arange(len(labels))
    for j, (key, c, symbol) in enumerate(
        [("blue", BLUE, "o"), ("pink", PINK, "s"), ("joint", INK, "D")]
    ):
        ax.scatter(
            spatial[key + "_entropy"],
            y + (j - 1) * 0.19,
            label=key.capitalize(),
            c=c,
            s=28,
            marker=symbol,
        )
    ax.set(
        yticks=y,
        yticklabels=[NAMES[n] for n in labels],
        xlim=(0, 1.025),
        xlabel="Normalized Shannon entropy",
    )
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(0.02, 0.98), frameon=False)
    save(fig, out, "entropy")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, key, title in zip(
        axes,
        ["distance_m", "direction_deg"],
        ["Transport distance (cm)", "Direction from +x (degrees)"],
        strict=True,
    ):
        values = [
            training.loc[training.dataset == k, key].to_numpy()
            * (100 if key == "distance_m" else 1)
            for k in labels
        ]
        ax.boxplot(
            values,
            orientation="horizontal",
            patch_artist=True,
            showfliers=True,
            boxprops=dict(facecolor="#C9E5E3", edgecolor=GREEN),
            whiskerprops=dict(color=GREEN),
            medianprops=dict(color=INK),
            flierprops=dict(marker=".", markersize=3),
        )
        ax.set(
            yticks=range(1, len(labels) + 1),
            yticklabels=[NAMES[k] for k in labels] if ax == axes[0] else [],
            xlabel=title,
        )
        ax.invert_yaxis()
        ax.grid(axis="x")
    fig.tight_layout()
    save(fig, out, "relative")


def failure_grid(s, labels, out, filename):
    fig, ax = plt.subplots(figsize=(7.45, 1.7 + 0.235 * len(s)))
    categories = ["sustained", FAILURES[4], *FAILURES[:4], FAILURES[-1]]
    matrix = np.array([s.stable if k == "sustained" else s[k] for k in categories]).T
    cmap = LinearSegmentedColormap.from_list(
        "freq", ["#F6F8F9", "#C5DEDD", "#39827E", "#15475A"]
    )
    np.testing.assert_array_equal(matrix.sum(axis=1), s.n)
    ax.imshow(
        matrix,
        cmap=cmap,
        aspect="auto",
        norm=mpl.colors.PowerNorm(gamma=0.55, vmin=0, vmax=s.n.max()),
    )
    ax.set(
        xticks=range(7),
        xticklabels=[
            "Sustained",
            "Lost after\nfirst hit",
            "Missed\ngrasp",
            "Failed\nlift",
            "Transit\ndrop",
            "Incorrect\nplacement",
            "Other",
        ],
        yticks=range(len(s)),
        yticklabels=labels,
    )
    ax.xaxis.tick_top()
    ax.tick_params(labelsize=8)
    for (i, j), v in np.ndenumerate(matrix):
        ax.text(
            j,
            i,
            str(v),
            ha="center",
            va="center",
            size=8,
            color="white" if v > 0.36 * s.n.max() else INK,
        )
    save(fig, out, filename)


def intervals(ax, summary, names, colors, minimum=0):
    span = 100 - minimum
    for i, (key, c) in enumerate(zip(names, colors, strict=True)):
        row = summary.loc[key]
        ax.plot(
            [100 * row.lo, 100 * row.hi],
            [i, i],
            lw=2.2,
            color=c,
            solid_capstyle="round",
        )
        ax.scatter(
            100 * row.rate, i, s=42, color=c, edgecolor="white", lw=0.8, zorder=3
        )
        ax.text(
            100 + 0.05 * span,
            i,
            f"{int(row.success)}/{int(row.n)}",
            ha="left",
            va="center",
            fontsize=9,
            color=c,
            weight="bold",
        )
    ax.set(
        yticks=np.arange(len(names)),
        yticklabels=[NAMES[k] for k in names],
        xticks=np.linspace(minimum, 100, 6),
        xlim=(minimum - 0.02 * span, 100 + 0.22 * span),
        ylim=(len(names) - 0.55, -0.45),
        xlabel="First-hit success (%) with 95% Wilson interval",
    )
    ax.grid(axis="x")
    ax.spines["bottom"].set_bounds(minimum, 100)


def acceptance(tables, out):
    attempts = pd.read_csv(tables / "attempts.csv")
    attempts["strategy"] = attempts["dataset"].str.replace(r"[0-9]+$", "", regex=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 2.65), sharey=True)
    for ax, axis in zip(axes, ("blue", "pink"), strict=True):
        counts = attempts.groupby([axis, "strategy"])["qualified"].agg(["sum", "size"])
        for strategy, label, color, offset in (
            ("random", "Random", BLUE, -0.18),
            ("targeted", "Targeted", GREEN, 0.18),
        ):
            data = counts.xs(strategy, level="strategy").reindex(REGIONS, fill_value=0)
            y = 100 * data["sum"] / data["size"].clip(lower=1)
            bars = ax.bar(
                np.arange(4) + offset, y, width=0.34, color=color, label=label
            )
            ax.bar_label(
                bars,
                labels=[f"{a}/{b}" if b else "—" for a, b in data.values],
                padding=2,
                fontsize=7.2,
            )
        ax.set(
            xticks=np.arange(4),
            xticklabels=REGIONS,
            ylim=(0, 115),
            yticks=[0, 25, 50, 75, 100],
            xlabel=axis.capitalize() + " cup · recorded start",
        )
        ax.grid(axis="y")
    axes[0].set_ylabel("Passing quality checks (%)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", ncols=2, frameon=False
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, out, "acceptance")


def performance(tables, out):
    s = pd.read_csv(tables / "summary.csv").set_index("model")
    fig, ax = plt.subplots(figsize=(7, 2.05))
    intervals(ax, s, ORIGINAL, PALETTE)
    save(fig, out, "matched")
    controls = [k for k in s.index if k.startswith(("random", "targeted"))]
    if controls:
        fig, ax = plt.subplots(figsize=(7, 1.4 + 0.34 * len(controls)))
        intervals(
            ax,
            s,
            ["broader"] + controls,
            [INK] + [BLUE if k.startswith("random") else GREEN for k in controls],
            minimum=5
            * math.floor(
                min(0.75, float(s.loc[["broader"] + controls, "lo"].min())) * 20
            ),
        )
        save(fig, out, "control")
        acceptance(tables, out)
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 2.0), gridspec_kw={"width_ratios": [1, 1.4]}
    )
    f = (
        pd.read_csv(tables / "loo.csv")
        .query("dataset=='broader-50'")
        .set_index("variant")
    )
    keys = ["mean", "joint", "centroid", "full"]
    vals = f.loc[keys, "mae"].values
    colors = [GRAY, GRAY, BLUE, GREEN]
    axes[0].barh(range(4), vals, color=colors, height=0.53)
    for i, v in enumerate(vals):
        axes[0].text(v + 0.003, i, f"{v:.4f}", va="center", fontsize=8)
    axes[0].set(
        yticks=range(4),
        yticklabels=[NAMES[k] for k in keys],
        xlabel="Held-out arm MAE (rad)",
        xlim=(0, 0.143),
        ylim=(3.55, -0.45),
    )
    intervals(axes[1], s, ["mean", "joint", "centroid", "broader-50"], colors)
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("First-hit success (%)")
    fig.tight_layout(pad=0.3)
    save(fig, out, "ablation")
    failure_grid(s, [NAMES[k] for k in s.index], out, "failures")
    restored = pd.read_csv(ROOT / "restored" / "summary.csv").set_index("model")
    labels = []
    for k in restored.index:
        data = NAMES[k.split("-")[0]]
        budget = "10k" if "10k" in k else "2k"
        obs = "archived" if k.endswith("-stale") else "refreshed"
        labels.append(f"{data} · {budget} · {obs}")
    failure_grid(restored, labels, out, "reset-failures")
    dist = pd.read_csv(tables / "distance.csv")
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for k, c, mark in zip(ORIGINAL, PALETTE, ["o", "s", "D", "^"], strict=True):
        g = dist[dist.model == k]
        ax.plot(
            g.quartile,
            100 * g.rate,
            label=NAMES[k],
            marker=mark,
            lw=1.8,
            color=c,
            ms=5.5,
        )
    ax.set(
        xticks=[1, 2, 3, 4],
        xticklabels=["Q1 · nearest", "Q2", "Q3", "Q4 · farthest"],
        ylim=(-3, 105),
        ylabel="First-hit success (%)",
    )
    ax.grid(axis="y")
    ax.legend(
        ncols=2, bbox_to_anchor=(1, 0.76), loc="upper left", frameon=False, numpoints=1
    )
    fig.tight_layout()
    save(fig, out, "proximity")


def act_figures(out):
    cases = pd.read_csv(ROOT / "audit/act_loss.csv")
    series = []
    for label, c in zip(
        ("baseline", "broader", "baseline-50", "broader-50"),
        [BLUE, GREEN, AMBER, PINK],
        strict=True,
    ):
        if label in ("baseline", "broader"):
            z = cases[cases.dataset == label]
        else:
            import re

            loss = []
            for suffix in ("", "-10k"):
                path = ROOT / "logs" / f"train-{label}{suffix}.log"
                loss.extend(map(float, re.findall(r"loss:([0-9.]+)", path.read_text())))
            assert len(loss) == 400
            z = pd.DataFrame(
                dict(dataset=label, step=np.arange(25, 10001, 25), loss=loss)
            )
        series.append((z, c))
    pd.concat([z for z, _ in series]).to_csv(out / "loss.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.1, 2.3))
    for z, c in series:
        ax.plot(z.step, z.loss, color=c, lw=0.6, alpha=0.25)
        ax.plot(
            z.step,
            z.loss.rolling(8, min_periods=1).mean(),
            lw=1.6,
            color=c,
            label=NAMES[z.dataset.iloc[0]],
        )
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.axvline(2000, ls=":", color=GRAY)
    ax.set(
        xlabel="Optimizer update",
        ylabel="Masked L1 loss",
        xlim=(0, 10000),
        yscale="log",
    )
    ax.set_yticks(
        [0.04, 0.06, 0.1, 0.2, 0.4, 0.8], [".04", ".06", ".1", ".2", ".4", ".8"]
    )
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="upper right", ncols=2)
    save(fig, out, "loss")
    label = "broader"
    ground = np.load(ROOT / "audit" / f"{label}-0.npz")["action"]
    fig, axes = plt.subplots(3, 2, figsize=(7.25, 4.45), sharex=True, sharey="row")
    for col, name in enumerate([label, label + "-10k"]):
        teacher = np.load(ROOT / "teacher01" / (name + "-0.npy"))
        closed = np.load(ROOT / "replay-broader" / (name + ".npy"))[:, 0, :8]
        for row, joint in enumerate([1, 6, 7]):
            ax = axes[row, col]
            for k, c, t in zip(
                [ground, teacher, closed],
                [INK, BLUE, AMBER],
                ["Recorded", "Teacher-forced", "Closed loop"],
                strict=True,
            ):
                ax.plot(
                    k[:630, joint],
                    color=c,
                    lw=1.2,
                    label=t,
                    ls="--" if t == "Teacher-forced" else "-",
                )
            for idx in [235, 515]:
                ax.axvline(idx, color=GRAY, lw=0.9, ls=":")
            if row == 0:
                ax.set_title(
                    ["Broader-26 · 2,000 updates", "Broader-26 · 10,000 updates"][col]
                )
            if col == 0:
                ax.set_ylabel(["Joint 2 (rad)", "Joint 7 (rad)", "Gripper"][row])
            if row == 2:
                ax.set(xlabel="Control step", xticks=[0, 120, 235, 360, 515, 600])
            ax.grid(axis="y")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncols=3,
        loc="upper center",
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93), pad=0.4)
    save(fig, out, "act-trace")
    fig, axes = plt.subplots(4, 2, figsize=(7, 7.4), sharex=True)
    for j, ax in enumerate(axes.flat):
        for a, c in zip((ground, teacher, closed), (INK, BLUE, AMBER), strict=True):
            ax.plot(a[:630, j], color=c, lw=1, ls="--" if a is teacher else "-")
        for idx in (235, 515):
            ax.axvline(idx, color=GRAY, lw=0.8, ls=":")
        if j >= 6:
            ax.set_xlabel("Control step")
        ax.set_title(f"Joint {j + 1} (rad)" if j < 7 else "Gripper command")
    fig.legend(
        axes[0, 0].lines[:3],
        ["Recorded", "Teacher-forced", "Closed loop"],
        loc="upper center",
        ncols=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, "act-all-joints")


def observation_grid(out, name, photos):
    fig, axes = plt.subplots(
        len(photos), len(photos[0]), figsize=(7.15, len(photos) * 2.04), squeeze=False
    )
    for row, items in enumerate(photos):
        for ax, (path, title) in zip(axes[row], items, strict=True):
            ax.imshow(Image.open(path))
            if name == "outcomes" and "-front-" in path.name:
                ax.set(xlim=(172, 396), ylim=(322, 154))
            ax.set_title(title, fontsize=8.3, loc="center", pad=3)
            ax.axis("off")
    fig.tight_layout(h_pad=0.85, w_pad=0.28, pad=0.1)
    save(fig, out, name)


def examples(out):
    observation_grid(
        out,
        "reset",
        [
            [
                (
                    EVIDENCE / "broader-10k/snapshots/trial-000-step-0000-wrist.png",
                    "Archived reset · trial 0",
                ),
                (
                    EVIDENCE / "broader-10k/snapshots/trial-003-step-0000-wrist.png",
                    "Archived reset · trial 3",
                ),
                (
                    ROOT / "camera03/broader-10k/H003-wrist-0.jpg",
                    "Refreshed reset · trial 3",
                ),
            ]
        ],
    )
    observation_grid(
        out,
        "outcomes",
        [
            [
                (
                    ROOT / "primary" / k / f"P{i:03d}-{cam}-{t}.jpg",
                    f"{caption} · {t / 60:g} s",
                )
                for cam, t in (("front", 360), ("wrist", 528), ("front", 624))
            ]
            for k, i, caption in [
                ("baseline", 0, "Missed grasp"),
                ("broader-50", 0, "Transient hit"),
                ("broader-50", 1, "Sustained"),
            ]
        ],
    )
    observation_grid(
        out, "viewer", [[(EVIDENCE / "baseline/viewer.png", "LeRobot episode 0")]]
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tables")
    p.add_argument("out")
    args = p.parse_args()
    tables = ROOT / args.tables
    out = ROOT / args.out
    out.mkdir()
    pipeline(out)
    distribution(tables, out)
    performance(tables, out)
    act_figures(out)
    examples(out)


if __name__ == "__main__":
    main()

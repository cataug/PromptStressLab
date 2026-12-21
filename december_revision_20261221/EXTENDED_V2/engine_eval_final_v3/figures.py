import numpy as np
import pandas as pd
from shared import LLMS, NAMES, SETS, P


def plots(stats, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import PercentFormatter

    folder.mkdir(exist_ok=True, parents=True)
    bg = "#FAF8F2"
    plt.rcParams.update(
        {
            "figure.facecolor": bg,
            "axes.facecolor": "#fffdf9",
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.edgecolor": "black",
            "axes.linewidth": 1.2,
            "pdf.fonttype": 42,
            "text.color": "black",
        }
    )

    def finish(fig, name):
        for fmt in ("pdf", "png"):
            fig.savefig(folder / (name + "." + fmt), bbox_inches="tight", pad_inches=0.18, dpi=240)
        plt.close(fig)

    def heat(df, title, subtitle, index, val, order, labels, low, high, file, cmap="viridis"):
        fig, axs = plt.subplots(1, 3, figsize=(17, 6.6))
        fig.subplots_adjust(left=0.125, right=0.99, top=0.81, bottom=0.15, wspace=0.065)
        fig.text(0.017, 0.935, title, size=20, weight="bold")
        fig.text(0.017, 0.875, subtitle, size=12)
        scale = Normalize(low, high)
        col = plt.get_cmap(cmap)
        for i, (ax, m) in enumerate(zip(axs, LLMS)):
            sub = df[df.model == m]
            mat = (
                sub.pivot(index="setting", columns=index, values=val)
                .reindex(index=SETS, columns=order)
                .to_numpy(float)
            )
            ax.imshow(mat, cmap=col, norm=scale, aspect="auto", alpha=0.92)
            ax.set_title(NAMES[m], weight="bold", fontsize=13, pad=10)
            ax.set_xticks(np.arange(len(labels)), labels, fontsize=11)
            ax.set_yticks(
                np.arange(len(SETS)),
                [s.replace("CrossNER-", "CN · ") for s in SETS] if i == 0 else [""] * len(SETS),
            )
            ax.tick_params(length=0, pad=6)
            for (r, c), v in np.ndenumerate(mat):
                lum = np.dot(col(scale(v))[:3], [0.21, 0.72, 0.07]) if np.isfinite(v) else 1
                ax.text(
                    c,
                    r,
                    "—" if not np.isfinite(v) else f"{v:.2f}",
                    fontsize=10,
                    color="white" if lum < 0.48 else "black",
                    ha="center",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=.13",
                        facecolor="black" if lum < 0.48 else "white",
                        alpha=0.16,
                        lw=0.6,
                        edgecolor="black",
                    ),
                )
            for line in (2.5, 7.5):
                ax.axhline(line, color="black", lw=1.35)
        fig.text(
            0.125,
            0.034,
            "CN = CrossNER.    — = undefined.    SciER has 16 evaluation documents.",
            size=10,
        )
        finish(fig, file)

    z = pd.read_csv(stats / "RQ1_quality.csv")
    heat(
        z,
        "Extraction quality across prompt conditions",
        "Mean record quality within each task. Rows use task-specific scoring rules.",
        "condition",
        "quality",
        list(P),
        list(P),
        0,
        1,
        "01_quality",
    )
    z = pd.read_csv(stats / "RQ2_correlations.csv")
    names = ["mpnet", "specter", "clip", "token_jaccard", "set_jaccard", "posix"]
    labels = ["MPNet", "SPECTER", "CLIP", "Token", "Set", "LL"]
    heat(
        z[z.target == "magnitude"],
        "Drift and the magnitude of quality changes",
        "Spearman correlation on valid adjacent transitions. Token and Set denote Jaccard distances. LL denotes the likelihood shift.",
        "metric",
        "rho",
        names,
        labels,
        -1,
        1,
        "02_correlations",
        "BrBG",
    )
    z = pd.read_csv(stats / "RQ3_detectors.csv")
    if "ap" not in z:
        z["ap"] = np.nan
    heat(
        z[z.event == "drop"],
        "Detection of quality losses",
        "Average precision on the same valid pairs within each row. A loss is a decrease of at least 0.10 in the task score.",
        "metric",
        "ap",
        names,
        labels,
        0,
        1,
        "03_detection",
    )
    df = pd.read_csv(stats / "RQ4_macro_family.csv")
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.9), sharey=True)
    fig.subplots_adjust(left=0.066, right=0.989, top=0.765, bottom=0.23, wspace=0.085)
    fig.text(
        0.015,
        0.929,
        "Transfer of review thresholds to held-out dataset families",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.015,
        0.864,
        "Equal-family averages. Points show thresholds calibrated for review budgets of 10%, 20% and 30%.",
        fontsize=12,
    )
    names = ["mpnet", "token_jaccard", "set_jaccard", "posix", "fusion"]
    labels = ["MPNet", "Token Jaccard", "Set Jaccard", "Likelihood", "MPNet + token"]
    handles = []
    xmax = max(0.45, min(1.0, df.review_rate.max() + 0.07))
    for j, (a, m) in enumerate(zip(axs, LLMS)):
        a.set(xlim=(0, xmax), ylim=(0, 1.02), xlabel="Observed share reviewed")
        a.set_title(NAMES[m], fontsize=13, weight="bold", pad=10)
        if not j:
            a.set_ylabel("Recall of quality losses")
        a.plot([0, 1], [0, 1], linestyle="--", color="#8c887f", lw=1.3, zorder=1)
        for i, metric in enumerate(names):
            v = df[
                (df.policy == "heldout_family") & (df.model == m) & (df.metric == metric)
            ].sort_values("budget")
            if not len(v):
                continue
            (line,) = a.plot(
                v.review_rate,
                v.recall,
                color=plt.cm.viridis(0.06 + 0.20 * i),
                marker="osD^P"[i],
                lw=2.2,
                ms=8,
                mec="black",
                mew=0.9,
                label=labels[i],
            )
            if not j:
                handles.append(line)
        for ax in (a.xaxis, a.yaxis):
            ax.set_major_formatter(PercentFormatter(1, decimals=0))
        a.grid(alpha=0.21)
    fig.legend(
        handles=handles,
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.018),
        frameon=True,
        edgecolor="black",
    )
    finish(fig, "04_transfer")

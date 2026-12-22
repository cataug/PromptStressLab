#!/usr/bin/env python3

from pathlib import Path
from datetime import datetime
import hashlib
import shutil
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path("/home/tahiti/PromptStressLab")
RUN = ROOT / "EXTENDED_V2/RQ_RUN_1_RECOVERED"
STATS = RUN / "FINAL_POSTHOC/STATS"
OUT = ROOT / "FIGURES_FINAL"

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
STAGE = OUT / (".working_posix_jaccard_" + STAMP)

OUT.mkdir(parents=True, exist_ok=True)
STAGE.mkdir(exist_ok=False)

DPI = 300

SETS = [
    "SciERC", "EBM-NLP", "SciER",
    "CrossNER-ai", "CrossNER-literature",
    "CrossNER-music", "CrossNER-politics",
    "CrossNER-science", "FiNER-139",
    "CUAD", "DocRED"
]

MODELS = [
    "qwen3_8b",
    "gemma_3_12b_it",
    "mistral_7b_instruct_v03"
]

MODEL_NAMES = dict(zip(MODELS, [
    "Qwen3-8B",
    "Gemma-3-12B-IT",
    "Mistral-7B-Instruct-v0.3"
]))

TRANSITIONS = [
    "P1->P2", "P2->P3", "P3->P4",
    "P4->P5", "P5->P6"
]

TL = [x.replace("->", " → ") for x in TRANSITIONS]

SHORT = {
    x: x.replace("CrossNER-", "CN-")
    for x in SETS
}

BASE = [
    "clip", "mpnet", "specter",
    "set_jaccard", "token_jaccard"
]

RAW = BASE + [x + "_active" for x in BASE] + ["posix"]

KEY = ["k", "setting", "model", "split", "transition"]
CELL = ["setting", "model", "transition"]

CREAM = "#FAF8F2"
PANEL = "#FFFDF7"
INK = "#171717"
RED = "#BD252C"
WHITE = "#FFFFFF"

VIR = plt.get_cmap("viridis")

MC = {
    MODELS[0]: VIR(.31),
    MODELS[1]: VIR(.58),
    MODELS[2]: VIR(.85),
}

MM = {
    MODELS[0]: "o",
    MODELS[1]: "D",
    MODELS[2]: "s"
}

METRIC_LABEL = {
    "posix": "POSIX",
    "token_jaccard": "Token Jaccard",
    "set_jaccard": "Set Jaccard",
    "mpnet": "PSI (MPNet)",
    "token_jaccard_active": "Token Jaccard (active)",
    "set_jaccard_active": "Set Jaccard (active)",
    "mpnet_active": "PSI (MPNet, active)",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 18,
    "axes.titlesize": 22,
    "axes.titleweight": "bold",
    "axes.labelsize": 19,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 17,
    "figure.facecolor": CREAM,
    "axes.facecolor": PANEL,
    "savefig.facecolor": CREAM,
    "axes.edgecolor": INK,
    "axes.linewidth": 1.4,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def require(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)

def sha256(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()

def read(p):
    require(p.is_file(), f"Missing file: {p}")
    x = pd.read_csv(p, dtype={"k": str}, low_memory=False)
    print(f"[READ] {p.name}: {len(x):,}")
    return x

def unique(df, cols):
    require(
        not df.duplicated(cols).any(),
        f"Duplicate keys: {cols}"
    )

def finite(df, cols):
    return np.isfinite(df[cols].to_numpy(float)).all(axis=1)

def box(ax, x, y, value, fs=13, **kwargs):
    return ax.text(
        x, y, value,
        ha="center",
        va="center",
        fontsize=fs,
        color=INK,
        zorder=20,
        bbox=dict(
            boxstyle="round,pad=0.20",
            facecolor=WHITE,
            edgecolor=RED,
            linewidth=1.5,
            alpha=1
        ),
        **kwargs
    )

def frame(ax, axis="x"):
    ax.set_facecolor(PANEL)
    ax.set_axisbelow(True)

    ax.grid(
        axis=axis,
        linestyle="--",
        linewidth=.8,
        alpha=.20,
        color=INK
    )

    for sp in ax.spines.values():
        sp.set_color(INK)
        sp.set_linewidth(1.35)

def save(fig, name):
    for fmt in ["png", "pdf"]:
        path = STAGE / f"{name}.{fmt}"

        fig.savefig(
            path,
            dpi=DPI,
            bbox_inches="tight",
            pad_inches=.22,
            facecolor=CREAM
        )

        require(
            path.stat().st_size > 1000,
            f"Empty figure: {path}"
        )

    plt.close(fig)
    print(f"[FIGURE] {name}", flush=True)

# ============================================================
# 1. EXACT RECONSTRUCTION OF EXISTING RQ2 SUPPORT
# ============================================================

ADJ_PATH = RUN / "STATS/adjacent.csv"

COR_PATH = (
    STATS / "RQ2_correlations_by_transition_and_support.csv"
)

FUS_PATH = STATS / "RQ3_fusion_scores.csv"

sources = [ADJ_PATH, COR_PATH]

a = read(ADJ_PATH)
cor = read(COR_PATH)

require(
    set(KEY + RAW + ["both_valid", "magnitude"]) <= set(a),
    "Unexpected adjacent.csv schema"
)

a = a[
    a["split"].eq("evaluation")
    & a["transition"].isin(TRANSITIONS)
].copy()

unique(a, KEY)

ref = cor[
    cor["support"].eq("valid")
    & cor["target"].eq("magnitude")
    & cor["transition"].isin(TRANSITIONS)
    & cor["metric"].eq("posix")
][CELL + ["n", "fusion_in_support"]].copy()

unique(ref, CELL)

require(
    len(ref) == len(SETS) * len(MODELS) * len(TRANSITIONS),
    "Incomplete RQ2 reference grid"
)

a = a.merge(
    ref,
    on=CELL,
    how="left",
    validate="many_to_one"
)

require(
    a["fusion_in_support"].notna().all(),
    "Missing RQ2 support flags"
)

if a["fusion_in_support"].eq(1).any():
    sources.append(FUS_PATH)

    fusion = read(FUS_PATH)
    unique(fusion, KEY)

    a = a.merge(
        fusion[KEY + ["fusion"]],
        on=KEY,
        how="left",
        validate="one_to_one"
    )

    fusion_ok = (
        a["fusion_in_support"].eq(0)
        | np.isfinite(a["fusion"])
    )
else:
    fusion_ok = np.ones(len(a), dtype=bool)

source_hashes = {
    str(p): sha256(p)
    for p in sources
}

original = a.copy()

a = a[
    a["both_valid"].eq(1)
    & finite(a, RAW)
    & fusion_ok
].copy()

counts = (
    a.groupby(CELL)
    .size()
    .rename("actual_n")
    .reset_index()
)

audit = ref.merge(
    counts,
    on=CELL,
    how="left"
)

audit["actual_n"] = audit["actual_n"].fillna(0).astype(int)

require(
    audit["n"].eq(audit["actual_n"]).all(),
    "Reconstructed support differs from published RQ2 support"
)

audit.to_csv(
    STAGE / "RQ2_POSIX_JACCARD_support_audit.csv",
    index=False
)

print("=" * 75)
print(f"Evaluation adjacent pairs : {len(original):,}")
print(f"Common valid RQ2 support  : {len(a):,}")
print(f"Excluded pairs            : {len(original)-len(a):,}")
print("Support reconstruction    : EXACT")
print("=" * 75)

# ============================================================
# 2. DISTRIBUTION STATISTICS
# ============================================================

metrics = [
    "posix",
    "token_jaccard",
    "set_jaccard",
    "mpnet",
    "token_jaccard_active",
    "set_jaccard_active",
    "mpnet_active"
]

rows = []

for s in SETS:
    for m in MODELS:
        for t in TRANSITIONS:

            g = a[
                a["setting"].eq(s)
                & a["model"].eq(m)
                & a["transition"].eq(t)
            ]

            for metric in metrics:
                z = g[metric].to_numpy(float)
                z = z[np.isfinite(z)]

                row = {
                    "setting": s,
                    "model": m,
                    "transition": t,
                    "metric": metric,
                    "n": len(z),
                }

                for key in [
                    "mean", "std", "min", "p05",
                    "q25", "median", "q75", "p95", "max"
                ]:
                    row[key] = np.nan

                if len(z):
                    q = np.quantile(
                        z, [0, .05, .25, .50, .75, .95, 1]
                    )

                    row.update(dict(zip([
                        "min", "p05", "q25",
                        "median", "q75", "p95", "max"
                    ], q)))

                    row["mean"] = z.mean()
                    row["std"] = (
                        z.std(ddof=1) if len(z) > 1 else np.nan
                    )

                rows.append(row)

dist = pd.DataFrame(rows)

dist.to_csv(
    STAGE / "RQ2_POSIX_JACCARD_distributions.csv",
    index=False
)

# ============================================================
# 3. GRADIENT QUANTILE GLYPHS
# ============================================================

def quantile_glyph(ax, row, y, color, marker):
    if not np.isfinite(row["median"]):
        return

    lo = row["p05"]
    q1 = row["q25"]
    med = row["median"]
    q3 = row["q75"]
    hi = row["p95"]

    height = .19

    # Central 90% interval.
    ax.plot(
        [lo, hi], [y, y],
        color=INK,
        lw=1.3,
        alpha=.8,
        zorder=2
    )

    for x in [lo, hi]:
        ax.plot(
            [x, x],
            [y-.06, y+.06],
            color=INK,
            lw=1.4,
            zorder=3
        )

    # Gradient-filled interquartile range.
    if q3 > q1:
        rect = Rectangle(
            (q1, y-height/2),
            q3-q1,
            height,
            facecolor="none",
            edgecolor=INK,
            linewidth=1.1,
            zorder=5
        )
        ax.add_patch(rect)

        cm = LinearSegmentedColormap.from_list(
            "quantile_gradient",
            [to_rgba(color, .20), to_rgba(color, .95)]
        )

        ax.imshow(
            np.linspace(0, 1, 150)[None, :],
            extent=[
                q1, q3,
                y-height/2,
                y+height/2
            ],
            aspect="auto",
            origin="lower",
            cmap=cm,
            clip_path=rect,
            clip_on=True,
            zorder=4
        )

    # Median marker.
    ax.scatter(
        med, y,
        marker=marker,
        s=65,
        color=color,
        edgecolors=INK,
        linewidths=1,
        zorder=7
    )

def distribution_figure(metric, title, filename):
    z = dist[dist["metric"].eq(metric)].copy()

    available = z["median"].notna()

    require(
        available.any(),
        f"No finite observations for {metric}"
    )

    left = min(0., float(z.loc[available, "p05"].min()))
    right = float(z.loc[available, "p95"].max())

    if metric != "posix":
        right = max(1., right)

    span = max(right-left, .01)

    right += .045 * span
    label_x = right + .095 * span

    fig, axs = plt.subplots(
        3, 4,
        figsize=(29, 19.5),
        constrained_layout=True
    )

    fig.suptitle(
        title,
        fontsize=32,
        fontweight="bold"
    )

    offsets = [-.25, 0, .25]

    for ax, setting in zip(axs.ravel(), SETS):
        frame(ax)

        for i in range(5):
            if i % 2 == 0:
                ax.axhspan(
                    i-.5, i+.5,
                    color="#E7E1CE",
                    alpha=.36,
                    zorder=0
                )

        for ti, t in enumerate(TRANSITIONS):
            for mi, m in enumerate(MODELS):
                row = z[
                    z["setting"].eq(setting)
                    & z["model"].eq(m)
                    & z["transition"].eq(t)
                ].iloc[0]

                y = ti + offsets[mi]

                if not np.isfinite(row["median"]):
                    continue

                quantile_glyph(
                    ax, row, y,
                    MC[m], MM[m]
                )

                box(
                    ax, label_x, y,
                    f"{row['median']:.3f}",
                    fs=12
                )

        ax.axvline(
            right,
            color=INK,
            lw=.8,
            alpha=.25
        )

        ax.set_title(
            SHORT[setting],
            pad=12
        )

        ax.set_ylim(4.55, -.55)
        ax.set_yticks(range(5), TL)

        ax.set_xlim(
            left-.02*span,
            right+.22*span
        )

        ticks = MaxNLocator(4).tick_values(left, right)

        ticks = ticks[
            (ticks >= left-1e-10)
            & (ticks <= right+1e-10)
        ]

        ax.set_xticks(ticks)
        ax.set_xlabel(METRIC_LABEL[metric])

    leg = axs.ravel()[-1]
    leg.axis("off")

    handles = [
        Line2D(
            [], [],
            marker=MM[m],
            markersize=12,
            markerfacecolor=MC[m],
            markeredgecolor=INK,
            linewidth=3,
            color=MC[m],
            label=MODEL_NAMES[m]
        )
        for m in MODELS
    ]

    handles += [
        Line2D(
            [], [],
            color=INK,
            linewidth=1.3,
            label="5th–95th percentiles"
        ),
        Rectangle(
            (0, 0), 1, 1,
            facecolor=VIR(.60),
            edgecolor=INK,
            label="Interquartile range"
        ),
        Rectangle(
            (0, 0), 1, 1,
            facecolor=WHITE,
            edgecolor=RED,
            label="Median value"
        )
    ]

    leg.legend(
        handles=handles,
        loc="center",
        frameon=True,
        facecolor=CREAM,
        edgecolor=INK,
        fontsize=17,
        labelspacing=1.5
    )

    fig.supxlabel(
        "Evaluation split; common jointly valid RQ2 support. "
        "Each glyph describes one dataset, model and prompt transition.",
        fontsize=17
    )

    save(fig, filename)

print("[STAGE] Distribution figures")

distribution_figure(
    "posix",
    "25 | Likelihood-based prompt sensitivity across transitions",
    "25_POSIX_distribution"
)

distribution_figure(
    "token_jaccard",
    "26a | Token-level lexical sensitivity across prompt transitions",
    "26a_Token_Jaccard_distribution"
)

distribution_figure(
    "set_jaccard",
    "26b | Set-level extraction sensitivity across prompt transitions",
    "26b_Set_Jaccard_distribution"
)

# ============================================================
# 4. DIRECT METRIC COMPARISON
# ============================================================

def correlation_figure(active=False):

    suffix = "_active" if active else ""

    selected = [
        "posix",
        "token_jaccard" + suffix,
        "set_jaccard" + suffix,
        "mpnet" + suffix
    ]

    colors = [
        VIR(.10),
        VIR(.32),
        VIR(.56),
        VIR(.86)
    ]

    markers = ["^", "s", "D", "o"]
    offsets = [-.30, -.10, .10, .30]

    z = cor[
        cor["support"].eq("valid")
        & cor["transition"].isin(TRANSITIONS)
        & cor["target"].eq("magnitude")
        & cor["metric"].isin(selected)
    ].copy()

    unique(z, CELL + ["metric"])

    expected = (
        len(SETS)
        * len(MODELS)
        * len(TRANSITIONS)
        * len(selected)
    )

    require(
        len(z) == expected,
        "Incomplete transition correlation grid"
    )

    fig, axs = plt.subplots(
        5, 3,
        figsize=(27, 38),
        constrained_layout=True
    )

    norm = (
        "Active-field normalization"
        if active else
        "All-field normalization"
    )

    fig.suptitle(
        "27 | Semantic, lexical and likelihood-based "
        "sensitivity versus extraction change\n" + norm,
        fontsize=31,
        fontweight="bold"
    )

    for ti, t in enumerate(TRANSITIONS):
        for mi, model in enumerate(MODELS):
            ax = axs[ti, mi]
            frame(ax)

            ax.axvspan(
                -1, 0,
                color=VIR(.05),
                alpha=.035,
                zorder=0
            )

            ax.axvspan(
                0, 1,
                color=VIR(.70),
                alpha=.055,
                zorder=0
            )

            ax.axvline(
                0,
                color=INK,
                linestyle="--",
                linewidth=1.6
            )

            for si, setting in enumerate(SETS):
                if si % 2 == 0:
                    ax.axhspan(
                        si-.5,
                        si+.5,
                        color="#E5DFCB",
                        alpha=.29,
                        zorder=0
                    )

                g = z[
                    z["setting"].eq(setting)
                    & z["model"].eq(model)
                    & z["transition"].eq(t)
                ].set_index("metric").reindex(selected)

                vals = g["rho"].to_numpy(float)

                finite_vals = vals[np.isfinite(vals)]

                # Grey span shows spread between metrics.
                if len(finite_vals) >= 2:
                    ax.plot(
                        [finite_vals.min(), finite_vals.max()],
                        [si, si],
                        color=INK,
                        alpha=.15,
                        linewidth=5,
                        solid_capstyle="round",
                        zorder=1
                    )

                for v, c, mk, offset in zip(
                    vals, colors, markers, offsets
                ):

                    if not np.isfinite(v):
                        continue

                    ax.plot(
                        [0, v],
                        [si+offset, si+offset],
                        color=c,
                        linewidth=2.3,
                        alpha=.70,
                        zorder=3
                    )

                    ax.scatter(
                        v,
                        si+offset,
                        color=c,
                        edgecolors=INK,
                        linewidths=.9,
                        marker=mk,
                        s=88,
                        zorder=5
                    )

                # Report the MPNet correlation in a
                # dedicated aligned annotation column.
                psi = vals[-1]

                if np.isfinite(psi):
                    box(
                        ax, 1.15, si,
                        f"{psi:+.2f}",
                        fs=13
                    )

            ax.set_xlim(-1.06, 1.30)
            ax.set_ylim(len(SETS)-.5, -.5)

            ax.set_xticks([-1, -.5, 0, .5, 1])

            ax.set_yticks(range(len(SETS)))

            ax.set_yticklabels(
                [SHORT[s] for s in SETS]
                if mi == 0 else
                [""] * len(SETS)
            )

            ax.set_title(
                f"{MODEL_NAMES[model]}\n{TL[ti]}",
                fontsize=20
            )

            if ti == 4:
                ax.set_xlabel("Spearman correlation (ρ)")

            ax.axvline(
                1.03,
                color=INK,
                lw=.8,
                alpha=.3
            )

    handles = [
        Line2D(
            [], [],
            color=color,
            marker=marker,
            markeredgecolor=INK,
            markersize=10,
            linewidth=3,
            label=METRIC_LABEL[metric]
        )
        for metric, color, marker in zip(
            selected, colors, markers
        )
    ]

    handles.append(
        Rectangle(
            (0, 0), 1, 1,
            facecolor=WHITE,
            edgecolor=RED,
            label="PSI correlation"
        )
    )

    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(.5, -.025),
        ncol=5,
        fontsize=17,
        frameon=True,
        facecolor=CREAM,
        edgecolor=INK
    )

    fig.supxlabel(
        "Spearman correlation with absolute strict-F1 change. "
        "All metrics use the same valid-pair support. "
        "Undefined correlations are omitted.",
        fontsize=17
    )

    tag = "27b" if active else "27a"
    typ = "active_fields" if active else "all_fields"

    z.to_csv(
        STAGE / f"{tag}_POSIX_JACCARD_PSI_{typ}.csv",
        index=False
    )

    save(
        fig,
        f"{tag}_POSIX_JACCARD_PSI_{typ}"
    )

print("[STAGE] Direct sensitivity comparison")

correlation_figure(active=False)
correlation_figure(active=True)

# ============================================================
# 5. VERIFY AND PUBLISH
# ============================================================

for path, digest in source_hashes.items():
    require(
        sha256(Path(path)) == digest,
        f"Source file changed: {path}"
    )

png = sorted(STAGE.glob("*.png"))
pdf = sorted(STAGE.glob("*.pdf"))

require(len(png) == 5, "Expected five PNG figures")
require(len(pdf) == 5, "Expected five PDF figures")

backup = OUT / "BACKUPS" / ("posix_jaccard_" + STAMP)

for p in sorted(STAGE.iterdir()):
    dst = OUT / p.name

    if dst.exists():
        backup.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dst, backup / p.name)

    p.replace(dst)

STAGE.rmdir()

print()
print("=" * 75)
print("DONE — POSIX, JACCARD AND PSI FIGURES")
print("=" * 75)
print("PNG figures       : 5")
print("PDF figures       : 5")
print("LLM generations   : 0")
print("Likelihood passes : 0")
print("Bootstrap reruns  : 0")
print("Source statistics : unchanged")
print("Output directory  :", OUT)

for p in sorted(OUT.glob("2[567]*.pdf")):
    print(" ", p.name)


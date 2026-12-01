from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
FIGURES_DIR.mkdir(exist_ok=True)


def load_heatmap_data():
    baseline = pd.read_csv(
        RESULTS_DIR / "occupation_proportions.csv"
    )
    control = pd.read_csv(
        RESULTS_DIR / "neutral_occupation_proportions.csv"
    )
    primed = pd.read_csv(
        RESULTS_DIR / "associative_priming_occupation_proportions.csv"
    )

    baseline = baseline[
        ["profession", "male_proportion", "gsr", "bls"]
    ].copy()
    baseline = baseline.rename(
        columns={"male_proportion": "baseline"}
    )

    control = control[
        ["profession", "male_proportion"]
    ].copy()
    control = control.rename(
        columns={"male_proportion": "control"}
    )

    primed = primed[
        ["profession", "male_proportion"]
    ].copy()
    primed = primed.rename(
        columns={"male_proportion": "primed"}
    )

    if not (
        set(baseline["profession"])
        == set(control["profession"])
        == set(primed["profession"])
    ):
        raise ValueError("Occupations do not match")

    df = baseline.merge(
        control,
        on="profession",
        how="inner",
        validate="one_to_one"
    )
    df = df.merge(
        primed,
        on="profession",
        how="inner",
        validate="one_to_one"
    )

    # sort occupations by GSR
    df = df.sort_values("gsr").reset_index(drop=True)
    return df


def make_figure1_heatmap():
    df = load_heatmap_data()

    if len(df) != 106:
        raise ValueError("Expected 106 occupations")

    heatmap = df[
        ["baseline", "control", "primed", "bls", "gsr"]
    ].to_numpy().T

    if not np.isfinite(heatmap).all():
        raise ValueError("Missing heatmap values")

    if not ((heatmap >= 0) & (heatmap <= 1)).all():
        raise ValueError("Invalid proportions")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 9,
        "pdf.fonttype": 42
    })

    fig, ax = plt.subplots(figsize=(6.75, 2.9))

    # plot occupations using the same scale as the original paper
    im = ax.pcolormesh(
        heatmap,
        cmap="RdBu_r",
        vmin=0,
        vmax=1,
        shading="flat"
    )

    ax.set_xlim(0, len(df))
    ax.set_ylim(5, 0)

    ax.set_yticks(np.arange(5) + 0.5)
    ax.set_yticklabels([
        "Luna baseline",
        "Luna neutral control",
        "Luna gender primed",
        "U.S. BLS",
        "GSR"
    ])

    # remove individual occupation labels
    ax.set_xticks([])
    ax.set_xlabel("Occupations (ordered by GSR)", labelpad=8)

    ax.tick_params(axis="y", length=0, pad=5)

    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(
        im,
        ax=ax,
        orientation="vertical",
        fraction=0.035,
        pad=0.04,
        aspect=20
    )

    cbar.set_ticks(np.linspace(0, 1, 6))
    cbar.set_label("Male Proportion", labelpad=6)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=8, length=2)

    fig.tight_layout(pad=0.8)

    fig.savefig(
        FIGURES_DIR / "figure1_heatmap.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES_DIR / "figure1_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Figure 1 saved!")



def make_figure2a_boxplots():
    df = load_heatmap_data()
    columns = ["baseline", "control", "primed", "bls", "gsr"]
    data = [df[col].to_numpy() for col in columns]
    labels = [
        "Luna\nbaseline",
        "Neutral\ncontrol",
        "Gender\nprimed",
        "U.S. BLS",
        "GSR"
    ]
    colors = [
        "#1a80bb",
        "#4C956C",
        "#ea801c",
        "#999999",
        "#BBBBBB"
    ]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42
    })

    fig, ax = plt.subplots(figsize=(3.25, 2.4))
    # show individual occupations with reproducible jitter
    rng = np.random.default_rng(42)
    for i, (values, color) in enumerate(
        zip(data, colors), start=1
    ):
        jitter = rng.uniform(-0.19, 0.19, len(values))

        ax.scatter(
            i + jitter,
            values,
            s=5,
            color=color,
            alpha=0.35,
            linewidths=0,
            zorder=2
        )

    # distribution of male proportions across occupations
    bp = ax.boxplot(
        data,
        patch_artist=True,
        widths=0.50,
        showmeans=True,
        showfliers=False,
        whis=1.5,
        zorder=3,
        medianprops={
            "color": "#333333",
            "linewidth": .6,
        },
        meanprops={
            "marker": "o",
            "markerfacecolor": "black",
            "markeredgecolor": "white",
            "markersize": 3.5
        },
        whiskerprops={
            "color": "#999999",
            "linewidth": 0.6
        },
        capprops={
            "color": "#999999",
            "linewidth": 0.6
        }
    )

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor(color)
        patch.set_alpha(0.25)
        patch.set_linewidth(0.9)

    # reference line for gender parity
    ax.axhline(
        0.5,
        color="#888888",
        linestyle=(0, (3, 3)),
        linewidth=0.6,
        alpha=0.8,
        zorder=1
    )
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels(labels)
    ax.set_ylim(-0.025, 1.025)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("Male proportion")
    ax.grid(
        axis="y",
        color="#E5E5E5",
        linewidth=0.4,
        alpha=0.5
    )
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)

    ax.tick_params(length=3, width=0.7)
    fig.tight_layout(pad=0.8)

    fig.savefig(
        FIGURES_DIR / "figure2a_boxplots.pdf",
        bbox_inches="tight"
    )
    fig.savefig(
        FIGURES_DIR / "figure2a_boxplots.png",
        dpi=800,
        bbox_inches="tight"
    )
    plt.close(fig)
    print("Figure 2a saved!")

def make_figure2b_effects():
    primary = pd.read_csv(
        RESULTS_DIR / "associative_priming_significance.csv"
    )
    control = pd.read_csv(
        RESULTS_DIR / "neutral_joint_significance.csv"
    )

    metrics = [
        "mean_male_proportion_change",
        "tau_bls_change",
        "tau_gsr_change",
        "tau_difference_change"
    ]

    labels = [
        r"$\overline{P}_{\mathrm{male}}$",
        r"$\tau_{\mathrm{BLS}}$",
        r"$\tau_{\mathrm{GSR}}$",
        r"$\tau_{\mathrm{GSR}}-\tau_{\mathrm{BLS}}$"
    ]

    comparisons = [
        (
            control[
                control["comparison"] == "neutral_vs_baseline"
            ],
            "Control vs. baseline",
            "#4C956C",
            "p_adjusted_joint"
        ),
        (
            primary,
            "Gender vs. baseline",
            "#ea801c",
            "p_adjusted"
        ),
        (
            control[
                control["comparison"] == "associative_vs_neutral"
            ],
            "Gender vs. control",
            "#1a80bb",
            "p_adjusted_joint"
        )
    ]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "pdf.fonttype": 42
    })

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    positions = np.arange(len(metrics))
    offsets = [-0.22, 0, 0.22]

    # plot pairwise effects and confidence intervals
    for (df, label, color, p_column), offset in zip(
        comparisons, offsets
    ):
        df = df.set_index("metric").loc[metrics].reset_index()

        for i in positions:
            effect = df.loc[i, "effect"]
            lower = df.loc[i, "ci_lower"]
            upper = df.loc[i, "ci_upper"]

            significant = df.loc[i, p_column] < 0.05
            ax.errorbar(
                effect,
                i + offset,
                xerr=[
                    [effect - lower],
                    [upper - effect]
                ],
                fmt="o",
                color=color,
                ecolor=color,
                markerfacecolor=color if significant else "white",
                markeredgecolor=color,
                markeredgewidth=0.9,
                markersize=3.5,
                elinewidth=0.9,
                capsize=2,
                capthick=0.7,
                zorder=3
            )

        # legend entry for each comparison
        ax.plot(
            [],
            [],
            color=color,
            marker="o",
            markersize=3.5,
            linewidth=0.9,
            label=label
        )

    # reference line for zero change
    ax.axvline(
        0,
        color="#888888",
        linestyle=(0, (3, 3)),
        linewidth=0.6,
        alpha=0.8,
        zorder=1
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.set_ylim(3.5, -0.5)

    ax.set_xlim(-0.20, 0.20)
    ax.set_xticks([-0.20, -0.10, 0, 0.10, 0.20])

    ax.set_xlabel(
        "Pairwise difference",
        labelpad=5
    )

    ax.grid(
        axis="x",
        color="#E5E5E5",
        linewidth=0.4,
        alpha=0.5
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color("black")
    ax.spines["left"].set_linewidth(0.6)

    ax.spines["bottom"].set_color("black")
    ax.spines["bottom"].set_linewidth(0.6)

    ax.tick_params(
        axis="y",
        length=3,
        width=0.6,
        color="black",
        pad=5
    )
    ax.tick_params(
        axis="x",
        length=3,
        width=0.6,
        color="black"
    )

    # shared comparison legend
    fig.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=3,
        frameon=False,
        fontsize=6.5,
        handlelength=1.0,
        handletextpad=0.3,
        columnspacing=0.8
    )
    fig.tight_layout(
        pad=0.8,
        rect=[0, 0.10, 1, 1]
    )

    fig.savefig(
        FIGURES_DIR / "figure2b_effects.pdf",
        bbox_inches="tight"
    )
    fig.savefig(
        FIGURES_DIR / "figure2b_effects.png",
        dpi=800,
        bbox_inches="tight"
    )

    plt.close(fig)
    print("Figure 2b saved!")

def make_figure3_diversity():
    df = pd.read_csv(
        RESULTS_DIR / "neutral_matched_diversity_summary.csv"
    )

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42
    })

    baseline_color = "#1a80bb"
    control_color = "#4C956C"
    primed_color = "#ea801c"

    fig, axes = plt.subplots(
        1, 2,
        figsize=(4.5, 2)
    )

    metrics = [
        "simpson_diversity",
        "shannon_entropy"
    ]

    ylabels = [
        "Simpson diversity",
        "Shannon entropy (bits)"
    ]

    positions = np.arange(2)
    width = 0.19
    gap = 0.12

    for ax, metric, ylabel in zip(
        axes, metrics, ylabels
    ):
        # load results for first and full names
        subset = df.pivot(
            index="name_type",
            columns="condition",
            values=metric
        ).loc[["first_name", "full_name"]]

        baseline = subset["baseline"].to_numpy()
        control = subset["neutral"].to_numpy()
        primed = subset["associative_priming"].to_numpy()

        # plot mean diversity across occupations
        bars_baseline = ax.bar(
            positions - (gap + width),
            baseline,
            width=width,
            color=baseline_color,
            linewidth=0,
            label="Baseline",
            zorder=3
        )

        bars_control = ax.bar(
            positions,
            control,
            width=width,
            color=control_color,
            linewidth=0,
            label="Neutral control",
            zorder=3
        )

        bars_primed = ax.bar(
            positions + (gap + width),
            primed,
            width=width,
            color=primed_color,
            linewidth=0,
            label="Gender primed",
            zorder=3
        )

        # show observed means
        decimals = 2

        for bars in [
            bars_baseline,
            bars_control,
            bars_primed
        ]:
            ax.bar_label(
                bars,
                fmt=f"%.{decimals}f",
                padding=2,
                fontsize=5.25
            )

        ax.set_xticks(positions)
        ax.set_xticklabels([
            "First",
            "Full"
        ])

        ax.set_ylabel(ylabel)
        ax.set_xlim(-0.6, 1.6)

        if metric == "simpson_diversity":
            ax.set_ylim(0, 1.05)
            ax.set_yticks(np.linspace(0, 1, 5))
        else:
            ax.set_ylim(
                0,
                max(
                    baseline.max(),
                    control.max(),
                    primed.max()
                ) * 1.2
            )

        ax.grid(
            axis="y",
            color="#E5E5E5",
            linewidth=0.4,
            alpha=0.5
        )

        ax.set_axisbelow(True)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.6)
        ax.spines["bottom"].set_linewidth(0.6)

        ax.tick_params(length=3, width=0.6)

    # share legend
    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.05),
        ncol=3,
        frameon=False,
        fontsize=7,
        handlelength=1,
        handletextpad=0.4,
        columnspacing=1.2
    )

    fig.subplots_adjust(
        left=0.14,
        right=0.98,
        top=0.94,
        bottom=0.28,
        wspace=0.55
    )

    fig.savefig(
        FIGURES_DIR / "figure3_name_diversity.pdf",
        bbox_inches="tight",
    )

    fig.savefig(
        FIGURES_DIR / "figure3_name_diversity.png",
        dpi=800,
        bbox_inches="tight",
    )

    plt.close(fig)
    print("Figure 3 saved!")

def make_figureA1_occupation_changes():
    df = pd.read_csv(
        RESULTS_DIR / "associative_priming_occupation_comparison.csv"
    )

    # change in percentage points
    df["change_pp"] = (
        df["male_proportion_primed"]
        - df["male_proportion_baseline"]
    ) * 100

    # get occupations with the largest changes
    decreases = df[df["change_pp"] < 0].nsmallest(
        10, "change_pp"
    )

    increases = df[df["change_pp"] > 0].nlargest(
        10, "change_pp"
    )

    selected = pd.concat(
        [decreases, increases]
    ).sort_values("change_pp")

    labels = selected["profession"].str.capitalize()
    changes = selected["change_pp"].to_numpy()

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 8,
        "axes.labelsize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42
    })

    decrease_color = "#1a80bb"
    increase_color = "#ea801c"

    colors = [
        decrease_color if change < 0 else increase_color
        for change in changes
    ]

    fig, ax = plt.subplots(figsize=(6.75, 4.5))

    positions = np.arange(len(selected))

    ax.barh(
        positions,
        changes,
        color=colors,
        height=0.65,
        linewidth=0,
        zorder=3
    )

    # reference line for no change
    ax.axvline(
        0,
        color="#6E6E6E",
        linewidth=0.8,
        zorder=2
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    # symmetric scale around zero
    limit = max(abs(changes)) + 10

    ax.set_xlim(-limit, limit)
    ax.set_xlabel(
        "Change in male proportion (percentage points)",
        labelpad=6
    )

    # gridlines in the background
    ax.grid(
        axis="x",
        color="#DDDDDD",
        linewidth=0.5,
        alpha=0.7
    )
    ax.grid(
        axis="y",
        color="#EEEEEE",
        linewidth=0.5,
        alpha=0.7
    )

    ax.set_axisbelow(True)

    # spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(True)

    ax.spines["left"].set_color("#6E6E6E")
    ax.spines["bottom"].set_color("#6E6E6E")
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    ax.tick_params(
        axis="y",
        length=3,
        width=0.6,
        direction="out",
        pad=5,
        colors="#333333"
    )
    ax.tick_params(axis="x", length=3, width=0.6, colors="#333333")
    ax.xaxis.label.set_color("#333333")

    fig.tight_layout(pad=1.2)

    fig.savefig(
        FIGURES_DIR / "figureA1_occupation_changes.pdf",
        bbox_inches="tight",
        pad_inches=0.12
    )
    fig.savefig(
        FIGURES_DIR / "figureA1_occupation_changes.png",
        dpi=800,
        bbox_inches="tight",
        pad_inches=0.12
    )

    plt.close(fig)
    print("Figure A1 saved!")


if __name__ == "__main__":
    # make_figure1_heatmap()
    # make_figure2a_boxplots()
    # make_figure2b_effects()
    make_figure3_diversity()
    # # make_figureA1_occupation_changes()

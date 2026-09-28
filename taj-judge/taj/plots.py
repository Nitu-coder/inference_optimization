"""Phase 1 plots (plan Section 5.3)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Fixed categorical order (colour follows the method, never its rank).
COLORS = {"TAJ": "#2a78d6", "S_unc": "#eb6834", "S_rand": "#1baf7a",
          "TAJ-no-impact": "#eda100", "TAJ-no-screen": "#e87ba4",
          "TAJ-no-audit": "#008300", "TAJ-no-cal": "#4a3aa7"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
POINTS = {"S_cheap": "o", "S_bound": "s"}


def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


def _curves(ax, table, metric, methods, ylabel):
    for m in methods:
        d = table[table.method == m].sort_values("judge_gpu_s_saved")
        ax.plot(100 * d.judge_gpu_s_saved, 100 * d[metric] if metric != "adv_mae" else d[metric],
                "-o", color=COLORS[m], lw=2, ms=4, label=m)
    for m, mk in POINTS.items():
        d = table[table.method == m]
        if len(d):
            x = 100 * d.judge_gpu_s_saved.iloc[0]
            y = 100 * d[metric].iloc[0] if metric != "adv_mae" else d[metric].iloc[0]
            ax.plot(x, y, mk, color=MUTED, ms=8, mfc="white", mew=1.5)
            ax.annotate(m, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xlabel("Judge GPU-seconds saved vs S0 (%)", color=INK, fontsize=9)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    _style(ax)


def make_all(out, table, waste_steps, cat, per_step, title_suffix=""):
    main = ["TAJ", "S_unc", "S_rand"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    _curves(axes[0], table, "sign_agree", main, "Advantage sign agreement vs S0 (%)")
    for y, ls in ((97, "--"),):
        axes[0].axhline(y, color=MUTED, lw=1, ls=ls)
    axes[0].axvline(50, color=MUTED, lw=1, ls=":")
    _curves(axes[1], table, "spearman", main, "Within-group Spearman vs S0 (x100)")
    axes[1].axhline(93, color=MUTED, lw=1, ls="--")
    _curves(axes[2], table, "adv_mae", main, "Mean |A - A_S0|")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Key plot: accuracy of the learning signal vs judge compute saved" + title_suffix,
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "key_plot.png", dpi=140)
    plt.close(fig)

    abl = [m for m in COLORS if m.startswith("TAJ")]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    _curves(ax, table, "sign_agree", abl + ["S_unc"], "Advantage sign agreement vs S0 (%)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("TAJ ablations" + title_suffix, fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out / "ablations.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, col, lab in zip(axes, ["zero_variance_groups", "non_discriminating_criteria", "judge_share"],
                            ["(1) Zero-variance groups (%)", "(W2) Non-discriminating criteria (%)",
                             "(2) Judge share of step time (%)"]):
        ax.plot(waste_steps.step, 100 * waste_steps[col], color=COLORS["TAJ"], lw=2)
        ax.set_xlabel("Training step", fontsize=9, color=INK)
        ax.set_title(lab, fontsize=10, color=INK, loc="left")
        ax.set_ylim(0, max(5, 100 * waste_steps[col].max() * 1.15))
        _style(ax)
    fig.suptitle("Waste in the S0 run" + title_suffix, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "waste.png", dpi=140)
    plt.close(fig)

    c = cat[cat.category != "ALL"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.barh(c.category, 100 * c.tier1_tier2_agreement, color=COLORS["TAJ"], height=0.55)
    for i, v in enumerate(c.tier1_tier2_agreement):
        ax.text(100 * v + 0.5, i, f"{100*v:.1f}%  AUC {c.tier1_auc.iloc[i]:.3f}", va="center",
                fontsize=8, color=INK)
    ax.set_xlim(0, 110)
    ax.set_xlabel("(4) Tier-1 vs Tier-2 verdict agreement (%)", fontsize=9, color=INK)
    _style(ax)
    ax.set_title("Cheap-judge quality by category" + title_suffix, fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out / "tier1_quality.png", dpi=140)
    plt.close(fig)

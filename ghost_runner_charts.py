"""
=============================================================
GHOST RUNNER — Visualizations
=============================================================
Author: Vaibhav Sridhar

Generates 4 publication-ready charts for the competition paper:
    1. RE24 heatmap         (re24_heatmap.png)
    2. BVAA leaderboard     (bvaa_leaderboard.png)
    3. Component breakdown  (bvaa_components.png)
    4. Monte Carlo dist.    (monte_carlo.png)

Run AFTER ghost_runner_bvaa.py and ghost_runner_data.py.

Files:
    ghost_runner_bvaa.py   (core engine)
    ghost_runner_data.py   (data pipeline)
    ghost_runner_charts.py <- YOU ARE HERE (visualizations)
=============================================================
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from ghost_runner_bvaa import (
    RE24, RE24_HISTORICAL, monte_carlo_bvaa, compute_season_bvaa
)

# =============================================================
# STYLE SETTINGS
# =============================================================

BLUE  = "#3266AD"
GREEN = "#639922"
RED   = "#E24B4A"
GRAY  = "#888780"
DARK  = "#1a1a1a"
LIGHT = "#f5f5f5"

plt.rcParams.update({
    "font.family":      "sans-serif",
    "font.size":        11,
    "axes.titlesize":   13,
    "axes.titleweight": "bold",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "figure.dpi":       150,
})


# =============================================================
# CHART 1: RE24 HEATMAP
# =============================================================

def chart_re24_heatmap():
    """
    Visualize all 24 base-out states as a color heatmap.
    Darker = higher run expectancy.
    """
    print("  Building Chart 1: RE24 Heatmap...")

    states = ["000","100","020","003","120","103","023","123"]
    labels = [
        "Bases\nEmpty", "Runner\non 1st", "Runner\non 2nd", "Runner\non 3rd",
        "1st &\n2nd",   "1st &\n3rd",    "2nd &\n3rd",     "Bases\nLoaded"
    ]

    # Build matrix: rows = states, cols = outs
    matrix = np.array([[RE24.get((s,o), 0) for o in range(3)] for s in states])

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, cmap="Blues", aspect="auto", vmin=0, vmax=2.5)

    # Labels
    ax.set_xticks(range(3))
    ax.set_xticklabels(["0 Outs", "1 Out", "2 Outs"], fontsize=12)
    ax.set_yticks(range(len(states)))
    ax.set_yticklabels(labels, fontsize=10)

    # Cell values
    for i in range(len(states)):
        for j in range(3):
            val = matrix[i, j]
            color = "white" if val > 1.2 else DARK
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=11, fontweight="bold", color=color)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Expected Runs to End of Inning", fontsize=10)

    ax.set_title("2025 Run Expectancy Matrix (RE24)\nSource: Statcast, 711,897 Plate Appearances",
                 pad=15)

    plt.tight_layout()
    plt.savefig("re24_heatmap.png", bbox_inches="tight", facecolor="white")
    plt.close()
    print("    Saved: re24_heatmap.png")


# =============================================================
# CHART 2: BVAA LEADERBOARD BAR CHART
# =============================================================

def chart_bvaa_leaderboard():
    """
    Horizontal bar chart of total BVAA for all players.
    Green = positive, Red = negative.
    """
    print("  Building Chart 2: BVAA Leaderboard...")

    players = [
        ("Bobby Witt Jr.",    +9.50),
        ("Elly De La Cruz",   +8.64),
        ("Jazz Chisholm Jr.", -1.45),
        ("Jose Altuve",       -3.60),
        ("Freddie Freeman",   -4.62),
    ]
    players_sorted = sorted(players, key=lambda x: x[1])

    names  = [p[0] for p in players_sorted]
    values = [p[1] for p in players_sorted]
    colors = [GREEN if v >= 0 else RED for v in values]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(names, values, color=colors, height=0.6, edgecolor="white")

    # Value labels
    for bar, val in zip(bars, values):
        x = val + 0.15 if val >= 0 else val - 0.15
        ha = "left" if val >= 0 else "right"
        ax.text(x, bar.get_y() + bar.get_height()/2,
                f"{val:+.2f}", va="center", ha=ha, fontweight="bold", fontsize=11)

    ax.axvline(0, color=DARK, linewidth=1.2)
    ax.set_xlabel("BVAA (Runs vs Average Baserunner)", fontsize=11)
    ax.set_title("Ghost Runner BVAA — 2025 Season\nRuns Created/Destroyed Through Baserunning Decisions",
                 pad=15)

    # Legend
    pos_patch = mpatches.Patch(color=GREEN, label="Above average baserunner")
    neg_patch = mpatches.Patch(color=RED,   label="Below average baserunner")
    ax.legend(handles=[pos_patch, neg_patch], loc="lower right", fontsize=10)

    ax.set_xlim(min(values) - 2, max(values) + 2)
    plt.tight_layout()
    plt.savefig("bvaa_leaderboard.png", bbox_inches="tight", facecolor="white")
    plt.close()
    print("    Saved: bvaa_leaderboard.png")


# =============================================================
# CHART 3: BVAA COMPONENT BREAKDOWN
# =============================================================

def chart_bvaa_components():
    """
    Stacked horizontal bar chart showing how each component
    contributes to a player's total BVAA.
    """
    print("  Building Chart 3: Component Breakdown...")

    data = {
        "Bobby Witt Jr.":    {"ADV": +8.38, "SB": +2.45, "TAG": +0.00, "DP": -1.33},
        "Elly De La Cruz":   {"ADV": +6.91, "SB": +2.74, "TAG": -0.02, "DP": -0.99},
        "Jazz Chisholm Jr.": {"ADV": -1.19, "SB": +1.69, "TAG": -0.04, "DP": -1.91},
        "Jose Altuve":       {"ADV": -1.58, "SB": -1.05, "TAG": -0.04, "DP": -0.93},
        "Freddie Freeman":   {"ADV": -3.34, "SB": +0.12, "TAG": -0.07, "DP": -1.33},
    }

    # Sort by total
    names   = sorted(data.keys(), key=lambda n: sum(data[n].values()))
    components = ["ADV", "SB", "TAG", "DP"]
    comp_colors = {
        "ADV": BLUE,
        "SB":  GREEN,
        "TAG": "#F5A623",
        "DP":  RED,
    }
    comp_labels = {
        "ADV": "BVAA-ADV (Extra base advancement)",
        "SB":  "BVAA-SB (Stolen base value)",
        "TAG": "BVAA-TAG (Sac fly tagging)",
        "DP":  "BVAA-DP (Double play disruption)",
    }

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, name in enumerate(names):
        left_pos = 0
        left_neg = 0
        for comp in components:
            val = data[name][comp]
            left = left_pos if val >= 0 else left_neg
            ax.barh(i, val, left=left, color=comp_colors[comp],
                    height=0.6, edgecolor="white", linewidth=0.5)
            if val >= 0:
                left_pos += val
            else:
                left_neg += val

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=11)
    ax.axvline(0, color=DARK, linewidth=1.2)
    ax.set_xlabel("BVAA Component (Runs vs Average)", fontsize=11)
    ax.set_title("BVAA Component Breakdown — 2025 Season\nWhat drives each player's baserunning value?",
                 pad=15)

    patches = [mpatches.Patch(color=comp_colors[c], label=comp_labels[c]) for c in components]
    ax.legend(handles=patches, loc="lower right", fontsize=9)

    plt.tight_layout()
    plt.savefig("bvaa_components.png", bbox_inches="tight", facecolor="white")
    plt.close()
    print("    Saved: bvaa_components.png")


# =============================================================
# CHART 4: MONTE CARLO DISTRIBUTION
# =============================================================

def chart_monte_carlo():
    """
    Histogram of simulated season BVAA distributions for
    best and worst runners, showing confidence intervals.
    """
    print("  Building Chart 4: Monte Carlo Distribution...")

    runners = [
        ("Bobby Witt Jr.",  +0.095, 425, BLUE),
        ("Elly De La Cruz", +0.086, 401, GREEN),
        ("Freddie Freeman", -0.046, 384, RED),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)

    for ax, (name, mu, opps, color) in zip(axes, runners):
        sim = monte_carlo_bvaa(mu, opps, 10000, seed=42)
        results = sim["raw_results"]

        bins = np.linspace(min(results), max(results), 40)
        ax.hist(results, bins=bins, color=color, alpha=0.75, edgecolor="white")

        # CI lines
        ax.axvline(sim["ci_90_lo"], color=DARK, linestyle="--", linewidth=1.2, label="90% CI")
        ax.axvline(sim["ci_90_hi"], color=DARK, linestyle="--", linewidth=1.2)
        ax.axvline(sim["expected_bvaa"], color=DARK, linewidth=2, label=f"Mean: {sim['expected_bvaa']:+.2f}")
        ax.axvline(0, color=GRAY, linewidth=1, linestyle=":")

        ax.set_title(f"{name}\nE[BVAA]={sim['expected_bvaa']:+.2f}, P(>0)={sim['pct_seasons_positive']}%",
                     fontsize=10)
        ax.set_xlabel("Season BVAA (runs)", fontsize=9)
        ax.set_ylabel("Simulated seasons", fontsize=9)
        ax.legend(fontsize=8)

    fig.suptitle("Monte Carlo Season Simulation — 10,000 Seasons per Player\nQuantifying signal vs. noise in BVAA estimates",
                 fontsize=12, fontweight="bold", y=1.02)

    plt.tight_layout()
    plt.savefig("monte_carlo.png", bbox_inches="tight", facecolor="white")
    plt.close()
    print("    Saved: monte_carlo.png")


# =============================================================
# MAIN
# =============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("  GHOST RUNNER — Generating Charts")
    print("=" * 60 + "\n")

    chart_re24_heatmap()
    chart_bvaa_leaderboard()
    chart_bvaa_components()
    chart_monte_carlo()

    print("\n  All charts saved. Add to competition paper:")
    print("    re24_heatmap.png    — RE24 state space visualization")
    print("    bvaa_leaderboard.png — Player rankings")
    print("    bvaa_components.png  — What drives each player's BVAA")
    print("    monte_carlo.png      — Confidence intervals")
    print()
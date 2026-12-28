"""
=============================================================
GHOST RUNNER — Data Pipeline
=============================================================

Pulls 2025 Statcast data via pybaseball, computes empirical
RE24, extracts per-player baserunning events, and feeds
everything into the BVAA engine from ghost_runner_bvaa.py

Run this file AFTER ghost_runner_bvaa.py to get real results.

Files:
    ghost_runner_bvaa.py   (core engine)
    ghost_runner_data.py   <- YOU ARE HERE (data pipeline)
    ghost_runner_charts.py (visualizations)
=============================================================
"""

import pandas as pd
import numpy as np
from pybaseball import statcast, statcast_sprint_speed, playerid_lookup, cache

# Import our BVAA engine
from ghost_runner_bvaa import (
    RE24, get_re, compute_season_bvaa, print_leaderboard,
    bvaa_sb, bvaa_dp, monte_carlo_bvaa, regress_to_mean
)

# Enable pybaseball cache so data is only downloaded once
cache.enable()


# =============================================================
# 1. LOAD 2025 STATCAST DATA
# =============================================================

def load_statcast(start="2025-03-27", end="2025-09-28"):
    """
    Pull full 2025 season Statcast data.
    First run takes 5-10 minutes. Cached after that.
    Returns cleaned DataFrame of plate appearance rows only.
    """
    print(f"\n[1] Loading Statcast data ({start} to {end})...")
    df = statcast(start_dt=start, end_dt=end)
    print(f"    Raw rows: {len(df):,}")

    # Keep only end-of-plate-appearance rows
    df = df[df["events"].notna()].copy()

    # Convert base columns: NaN = empty, any number = player ID = occupied
    df["on_1b_id"] = df["on_1b"].fillna(0).astype(int)
    df["on_2b_id"] = df["on_2b"].fillna(0).astype(int)
    df["on_3b_id"] = df["on_3b"].fillna(0).astype(int)

    # Build base state string matching RE24 keys
    # e.g. runner on 1st and 2nd = "120"
    df["base_state"] = (
        df["on_1b_id"].clip(0,1).astype(str) +
        df["on_2b_id"].apply(lambda x: "2" if x > 0 else "0") +
        df["on_3b_id"].apply(lambda x: "3" if x > 0 else "0")
    )

    # Post-play base state
    for col in ["post_on_1b", "post_on_2b", "post_on_3b"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = df[col].fillna(0).astype(int)

    df["post_base_state"] = (
        df["post_on_1b"].clip(0,1).astype(str) +
        df["post_on_2b"].apply(lambda x: "2" if x > 0 else "0") +
        df["post_on_3b"].apply(lambda x: "3" if x > 0 else "0")
    )

    # Outs and runs
    df["outs_before"] = df["outs_when_up"].fillna(0).astype(int)
    df["post_bat_score"] = df["post_bat_score"].fillna(0)
    df["bat_score"]      = df["bat_score"].fillna(0)
    df["runs_scored"]    = (df["post_bat_score"] - df["bat_score"]).clip(lower=0).astype(int)

    print(f"    Cleaned PA rows: {len(df):,}")
    return df


# =============================================================
# 2. COMPUTE EMPIRICAL RE24
# =============================================================

def compute_re24(df):
    """
    Build 2025 RE24 table from real Statcast data.

    Method: for each half-inning, reverse-cumsum runs scored
    to get runs-to-end-of-inning for each plate appearance.
    Then average by (base_state, outs).

    Returns dict[(base_state, outs)] -> float
    """
    print("\n[2] Computing empirical RE24 from 2025 data...")

    df = df.copy()
    df["half_inning"] = (
        df["game_pk"].astype(str) + "_" +
        df["inning"].astype(str) + "_" +
        df["inning_topbot"].astype(str)
    )

    df = df.sort_values(["half_inning", "at_bat_number"])
    df["runs_roi"] = df.groupby("half_inning")["runs_scored"].transform(
        lambda x: x[::-1].cumsum()[::-1]
    )

    re_table = df.groupby(["base_state", "outs_before"])["runs_roi"].mean()

    re24_empirical = {}
    for (state, outs), val in re_table.items():
        if outs in (0, 1, 2) and len(state) == 3:
            re24_empirical[(state, int(outs))] = round(float(val), 4)

    # Fill any missing cells with our hardcoded values
    for key, val in RE24.items():
        if key not in re24_empirical:
            re24_empirical[key] = val

    print(f"\n  {'State':<8} {'0 out':>8} {'1 out':>8} {'2 out':>8}")
    print("  " + "-" * 36)
    for state in ["000","100","020","003","120","103","023","123"]:
        vals = [re24_empirical.get((state,o), float("nan")) for o in range(3)]
        print(f"  {state:<8} {vals[0]:>8.3f} {vals[1]:>8.3f} {vals[2]:>8.3f}")

    return re24_empirical


# =============================================================
# 3. COMPUTE LEAGUE AVERAGE BASELINES
# =============================================================

def compute_baselines(df):
    """
    For each (event_type, base_state, outs) combination,
    compute the average RE outcome across all MLB runners.
    This is the baseline every individual runner is compared to.
    """
    print("\n[3] Computing league average baselines...")

    df = df.copy()
    df["re_after_runs"] = df.apply(
        lambda r: get_re(r["post_base_state"], r["outs_before"]) + r["runs_scored"],
        axis=1
    )

    # Baseline for advancement decisions (singles + doubles)
    avg_adv = (
        df[df["events"].isin(["single","double"])]
        .groupby(["events","base_state","outs_before"])["re_after_runs"]
        .mean()
    )

    # Baseline for tagging decisions (sac flies)
    avg_tag = (
        df[df["events"] == "sac_fly"]
        .groupby(["base_state","outs_before"])["re_after_runs"]
        .mean()
    )

    print("    Done.")
    return avg_adv, avg_tag


# =============================================================
# 4. EXTRACT PLAYER BASERUNNING EVENTS
# =============================================================

def get_player_id(name):
    """Look up MLB player ID from name."""
    parts = name.split(" ", 1)
    first, last = parts[0], parts[1] if len(parts) > 1 else ""
    result = playerid_lookup(last, first)
    if result.empty:
        print(f"    [WARN] Could not find player: {name}")
        return None
    return int(result.sort_values("mlb_played_last", ascending=False).iloc[0]["key_mlbam"])


def extract_events(df, player_id, player_name):
    """
    Get all plate appearances where player was a baserunner.
    Returns DataFrame of their baserunning opportunities.
    """
    mask = (
        (df["on_1b_id"] == player_id) |
        (df["on_2b_id"] == player_id) |
        (df["on_3b_id"] == player_id)
    )
    events = df[mask].copy()

    if events.empty:
        print(f"    [WARN] No events found for {player_name} (ID: {player_id})")
        return pd.DataFrame()

    events["runner_base"] = np.where(
        events["on_1b_id"] == player_id, "1st",
        np.where(events["on_2b_id"] == player_id, "2nd", "3rd")
    )

    return events


# =============================================================
# 5. COMPUTE BVAA FROM REAL EVENTS
# =============================================================

def compute_player_bvaa(player_name, player_id, df, avg_adv, avg_tag,
                        sb_count, cs_count):
    """
    Compute all 4 BVAA components for one player.

    Args:
        player_name: display name
        player_id:   MLB MLBAM ID
        df:          full Statcast DataFrame
        avg_adv:     league average ADV baseline
        avg_tag:     league average TAG baseline
        sb_count:    stolen bases (from Baseball Reference)
        cs_count:    caught stealing (from Baseball Reference)

    Returns:
        SeasonBVAA dict
    """
    events = extract_events(df, player_id, player_name)
    if events.empty:
        return None

    print(f"\n  {player_name}: {len(events)} opportunities")

    # --- BVAA-ADV ---
    adv_events = events[events["events"].isin(["single","double"])]
    adv_total = 0
    for _, row in adv_events.iterrows():
        actual = get_re(row["post_base_state"], row["outs_before"]) + row["runs_scored"]
        try:
            baseline = avg_adv.loc[(row["events"], row["base_state"], row["outs_before"])]
        except KeyError:
            baseline = actual
        adv_total += actual - baseline

    # --- BVAA-TAG ---
    tag_events = events[events["events"] == "sac_fly"]
    tag_total = 0
    for _, row in tag_events.iterrows():
        actual = get_re(row["post_base_state"], row["outs_before"]) + row["runs_scored"]
        try:
            baseline = avg_tag.loc[(row["base_state"], row["outs_before"])]
        except KeyError:
            baseline = actual
        tag_total += actual - baseline

    # --- BVAA-DP ---
    gidp_count = len(events[events["events"] == "grounded_into_double_play"])
    dp_total = bvaa_dp(gidp_count)

    # --- BVAA-SB ---
    sb_total = bvaa_sb(sb_count, cs_count)

    return compute_season_bvaa(
        player_name,
        adv=round(adv_total, 3),
        sb=sb_total,
        tag=round(tag_total, 3),
        dp=dp_total,
    )


# =============================================================
# 6. MAIN — RUN FULL PIPELINE
# =============================================================

# 2025 SB/CS from Baseball Reference
SB_CS_2025 = {
    "Bobby Witt Jr.":    {"sb": 38, "cs": 9},
    "Elly De La Cruz":   {"sb": 37, "cs": 8},
    "Jazz Chisholm Jr.": {"sb": 31, "cs": 8},
    "Jose Altuve":       {"sb": 10, "cs": 6},
    "Freddie Freeman":   {"sb": 6,  "cs": 2},
}

# MLB player IDs
PLAYER_IDS = {
    "Bobby Witt Jr.":    677951,
    "Elly De La Cruz":   682829,
    "Jazz Chisholm Jr.": 665742,
    "Jose Altuve":       514888,
    "Freddie Freeman":   518692,
}


if __name__ == "__main__":

    print("=" * 60)
    print("  GHOST RUNNER — Data Pipeline (2025)")
    print("=" * 60)

    # Step 1: Load data
    df = load_statcast()

    # Step 2: Compute RE24
    re24_2025 = compute_re24(df)
    pd.DataFrame(
        [{"base_state": k[0], "outs": k[1], "run_expectancy": v}
         for k, v in re24_2025.items()]
    ).sort_values(["base_state","outs"]).to_csv("re24_2025.csv", index=False)
    print("\n    Saved: re24_2025.csv")

    # Step 3: League baselines
    avg_adv, avg_tag = compute_baselines(df)

    # Step 4 & 5: Per-player BVAA
    print("\n[4] Computing BVAA for each player...")
    results = []
    for name, pid in PLAYER_IDS.items():
        sb = SB_CS_2025[name]["sb"]
        cs = SB_CS_2025[name]["cs"]
        result = compute_player_bvaa(name, pid, df, avg_adv, avg_tag, sb, cs)
        if result:
            results.append(result)

    # Step 6: Print leaderboard
    print("\n[5] Final Results")
    print_leaderboard(results)

    # Step 7: Monte Carlo CIs
    print("[6] Monte Carlo Confidence Intervals\n")
    print(f"  {'Player':<22} {'E[BVAA]':>8} {'SD':>6} {'90% CI':>18} {'P(>0)':>7}")
    print("  " + "-" * 65)
    for r in sorted(results, key=lambda x: -x["TOTAL"]):
        mu   = r["TOTAL"] / 100
        opps = 400
        sim  = monte_carlo_bvaa(mu, opps, 10000, seed=42)
        ci   = f"[{sim['ci_90_lo']:+.2f}, {sim['ci_90_hi']:+.2f}]"
        print(f"  {r['name']:<22} {sim['expected_bvaa']:>+8.3f} "
              f"{sim['std_dev']:>6.3f} {ci:>18} "
              f"{sim['pct_seasons_positive']:>6.1f}%")

    # Step 8: Save results
    pd.DataFrame(results).to_csv("bvaa_2025_results.csv", index=False)
    print("\n    Saved: bvaa_2025_results.csv")
    print("\n    Run ghost_runner_charts.py to generate visualizations.")
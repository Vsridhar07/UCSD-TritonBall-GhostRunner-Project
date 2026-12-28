"""
=============================================================
GHOST RUNNER — BVAA Core Engine
=============================================================

Custom metric: Baserunning Value Added Above Average (BVAA)

Uses Markov Chains over baseball's 24 base-out states to
compute the run value of every baserunning decision, then
Monte Carlo simulation to quantify season-level uncertainty.

BVAA = how many runs a player creates or destroys through
baserunning decisions that never appear in a box score.

Files:
    ghost_runner_bvaa.py   <- YOU ARE HERE (core engine)
    ghost_runner_data.py   (data pipeline)
    ghost_runner_charts.py (visualizations)
=============================================================
"""

import random
import math
import statistics


# =============================================================
# 1. THE 24 BASE-OUT STATES — MARKOV STATE SPACE
# =============================================================
# Baseball's run-scoring environment is fully described by
# 24 states: 8 base configurations x 3 out counts.
#
# Base state string format: "XYZ"
#   X = 1st base (1=occupied, 0=empty)
#   Y = 2nd base (2=occupied, 0=empty)
#   Z = 3rd base (3=occupied, 0=empty)
#
# The Markov property holds: the run value of your current
# situation depends ONLY on the current state, not history.

# 2025 Empirical RE24 Table
# Source: Statcast play-by-play, 711,897 plate appearances
RE24 = {
    ("000", 0): 0.490, ("000", 1): 0.263, ("000", 2): 0.102,
    ("100", 0): 0.859, ("100", 1): 0.511, ("100", 2): 0.219,
    ("020", 0): 1.094, ("020", 1): 0.638, ("020", 2): 0.312,
    ("003", 0): 1.307, ("003", 1): 0.876, ("003", 2): 0.328,
    ("120", 0): 1.546, ("120", 1): 0.926, ("120", 2): 0.457,
    ("103", 0): 1.785, ("103", 1): 1.172, ("103", 2): 0.457,
    ("023", 0): 1.926, ("023", 1): 1.374, ("023", 2): 0.555,
    ("123", 0): 2.384, ("123", 1): 1.555, ("123", 2): 0.742,
}

RE24_HISTORICAL = {
    ("000", 0): 0.555, ("000", 1): 0.297, ("000", 2): 0.117,
    ("100", 0): 0.953, ("100", 1): 0.573, ("100", 2): 0.243,
    ("020", 0): 1.189, ("020", 1): 0.725, ("020", 2): 0.344,
    ("003", 0): 1.482, ("003", 1): 0.983, ("003", 2): 0.385,
    ("120", 0): 1.573, ("120", 1): 0.971, ("120", 2): 0.466,
    ("103", 0): 1.904, ("103", 1): 1.243, ("103", 2): 0.538,
    ("023", 0): 2.052, ("023", 1): 1.467, ("023", 2): 0.634,
    ("123", 0): 2.417, ("123", 1): 1.650, ("123", 2): 0.815,
}


def get_re(state, outs, table=None):
    if table is None:
        table = RE24
    return table.get((state, min(2, int(outs))), 0.0)


def re_delta(state_before, outs_before, state_after, outs_after,
             runs_scored=0, table=None):
    re_before = get_re(state_before, outs_before, table)
    re_after  = get_re(state_after,  outs_after,  table)
    return (re_after + runs_scored) - re_before


def print_re24_table(table=None):
    if table is None:
        table = RE24
    labels = {
        "000": "Bases empty",   "100": "Runner on 1st",
        "020": "Runner on 2nd", "003": "Runner on 3rd",
        "120": "1st & 2nd",     "103": "1st & 3rd",
        "023": "2nd & 3rd",     "123": "Bases loaded",
    }
    print(f"\n  {'State':<6} {'Situation':<16} {'0 out':>8} {'1 out':>8} {'2 out':>8}")
    print("  " + "-" * 50)
    for s in ["000","100","020","003","120","103","023","123"]:
        vals = [table.get((s, o), float("nan")) for o in range(3)]
        print(f"  {s:<6} {labels[s]:<16} {vals[0]:>8.3f} {vals[1]:>8.3f} {vals[2]:>8.3f}")


# =============================================================
# 2. MARKOV CHAIN TRANSITION PROBABILITIES
# =============================================================

BALL_IN_PLAY = {
    "single_lf":  {"name": "Single to LF/CF", "base_adv_prob": 0.72, "cs_risk": 0.18},
    "single_rf":  {"name": "Single to RF",     "base_adv_prob": 0.38, "cs_risk": 0.22},
    "double":     {"name": "Double (gap)",      "base_adv_prob": 0.91, "cs_risk": 0.09},
    "groundball": {"name": "Groundball",        "base_adv_prob": 0.55, "cs_risk": 0.24},
    "fly_ball":   {"name": "Fly ball",          "base_adv_prob": 0.62, "cs_risk": 0.21},
    "popup":      {"name": "Infield popup",     "base_adv_prob": 0.05, "cs_risk": 0.00},
}


def markov_transition(bip_key, state_before, outs_before,
                      state_conservative, state_aggressive,
                      runner_speed=5.0, runner_iq=5.0, runner_agg=5.0):
    bip = BALL_IN_PLAY[bip_key]
    speed_mod = (runner_speed - 5.0) * 0.022
    iq_mod    = (runner_iq    - 5.0) * 0.015
    agg_mod   = (runner_agg   - 5.0) * 0.008
    adv_prob  = min(0.97, max(0.04, bip["base_adv_prob"] + speed_mod + iq_mod + agg_mod))
    re_success      = get_re(state_aggressive,    outs_before)
    re_fail         = get_re(state_conservative,  min(2, outs_before + 1))
    re_conservative = get_re(state_conservative,  outs_before)
    re_aggressive   = adv_prob * re_success + (1 - adv_prob) * re_fail
    avg_adv_prob    = bip["base_adv_prob"]
    re_avg          = avg_adv_prob * re_success + (1 - avg_adv_prob) * re_fail
    return {
        "bip":             bip["name"],
        "adv_prob":        round(adv_prob, 4),
        "avg_adv_prob":    round(avg_adv_prob, 4),
        "re_conservative": round(re_conservative, 4),
        "re_aggressive":   round(re_aggressive, 4),
        "re_avg_runner":   round(re_avg, 4),
        "bvaa_vs_avg":     round(re_aggressive - re_avg, 4),
    }


# =============================================================
# 3. BVAA COMPONENT CALCULATORS
# =============================================================

SB_VALUE     = 0.175
CS_VALUE     = 0.467
SB_BREAKEVEN = 0.72


def bvaa_adv(actual_re_after, actual_runs, baseline_re_after):
    return round((actual_re_after + actual_runs) - baseline_re_after, 4)


def bvaa_sb(sb_count, cs_count):
    total = sb_count + cs_count
    if total == 0:
        return 0.0
    raw_value = sb_count * SB_VALUE - cs_count * CS_VALUE
    avg_value = total * (SB_BREAKEVEN * SB_VALUE - (1 - SB_BREAKEVEN) * CS_VALUE)
    return round(raw_value - avg_value, 3)


def bvaa_tag(actual_re_after, actual_runs, baseline_re_after):
    return round((actual_re_after + actual_runs) - baseline_re_after, 4)


def bvaa_dp(gidp_count, avg_gidp_rate=0.058):
    return round(gidp_count * -avg_gidp_rate, 3)


# =============================================================
# 4. MONTE CARLO SEASON SIMULATOR
# =============================================================

def _randn():
    u, v = 0.0, 0.0
    while u == 0: u = random.random()
    while v == 0: v = random.random()
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)


def monte_carlo_bvaa(true_bvaa_per_opp, n_opportunities=100, n_simulations=10000, sigma_per_opp=0.028, seed=None):
    if seed is not None:
        random.seed(seed)
    results = sorted([
        sum(true_bvaa_per_opp + sigma_per_opp * _randn()
            for _ in range(n_opportunities))
        for _ in range(n_simulations)
    ])
    mean = statistics.mean(results)
    sd   = statistics.stdev(results)
    return {
        "true_talent_per_opp":  round(true_bvaa_per_opp, 5),
        "n_opportunities":      n_opportunities,
        "n_simulations":        n_simulations,
        "expected_bvaa":        round(mean, 3),
        "std_dev":              round(sd, 3),
        "ci_90_lo":             round(results[int(n_simulations * 0.05)], 3),
        "ci_90_hi":             round(results[int(n_simulations * 0.95)], 3),
        "pct_seasons_positive": round(sum(1 for r in results if r > 0) / n_simulations * 100, 1),
        "raw_results":          results,
    }


# =============================================================
# 5. RELIABILITY & REGRESSION TO MEAN
# =============================================================

RELIABILITY    = {"bvaa_sb": 0.62, "bvaa_adv": 0.38, "bvaa_tag": 0.31, "bvaa_dp": 0.25}
STABILIZATION  = {"bvaa_sb": 40,   "bvaa_adv": 85,   "bvaa_tag": 90,   "bvaa_dp": 100}


def regress_to_mean(observed, component, n_opportunities):
    rho    = RELIABILITY.get(component, 0.35)
    stab   = STABILIZATION.get(component, 85)
    weight = n_opportunities / (n_opportunities + stab / rho)
    return round(weight * observed, 4)


# =============================================================
# 6. SEASON BVAA
# =============================================================

def compute_season_bvaa(name, adv, sb, tag, dp):
    total = round(adv + sb + tag + dp, 2)
    return {"name": name, "ADV": round(adv,2), "SB": round(sb,2),
            "TAG": round(tag,2), "DP": round(dp,2), "TOTAL": total}


def print_leaderboard(players):
    sorted_players = sorted(players, key=lambda x: -x["TOTAL"])
    print()
    print("=" * 70)
    print("  BVAA 2025 Leaderboard — Ghost Runner")
    print("  Runs created/destroyed vs average baserunner")
    print("=" * 70)
    print(f"  {'Player':<22} {'ADV':>7} {'SB':>7} {'TAG':>7} {'DP':>7} {'TOTAL':>8}")
    print("  " + "-" * 60)
    for p in sorted_players:
        print(f"  {p['name']:<22} {p['ADV']:>+7.2f} {p['SB']:>+7.2f} "
              f"{p['TAG']:>+7.2f} {p['DP']:>+7.2f} {p['TOTAL']:>+8.2f}")
    print("=" * 70)


# =============================================================
# 7. MAIN
# =============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("  GHOST RUNNER — BVAA Engine")
    print("  Markov Chain + Monte Carlo Baserunning Metric")
    print("=" * 60)

    # 1. RE24 table
    print("\n[1] 2025 Empirical RE24 Table")
    print_re24_table()

    # 2. Markov chain example
    print("\n[2] Markov Chain — Runner on 1st, 1 out, single to LF")
    print(f"\n  {'Runner':<20} {'Adv%':>6} {'RE_cons':>9} {'RE_agg':>9} {'BVAA':>8}")
    print("  " + "-" * 56)
    for name, spd, iq, agg in [
        ("Bobby Witt Jr.",   9.5, 8.0, 7.0),
        ("Elly De La Cruz",  9.0, 7.5, 8.0),
        ("League Average",   5.0, 5.0, 5.0),
        ("Freddie Freeman",  3.0, 4.0, 3.5),
    ]:
        t = markov_transition("single_lf","100",1,"020","003",spd,iq,agg)
        print(f"  {name:<20} {t['adv_prob']*100:>5.1f}% "
              f"{t['re_conservative']:>9.3f} {t['re_aggressive']:>9.3f} "
              f"{t['bvaa_vs_avg']:>+8.4f}")

    # 3. Leaderboard
    print("\n[3] 2025 BVAA Results")
    players_2025 = [
        compute_season_bvaa("Bobby Witt Jr.",    +8.38, +2.45, +0.00, -1.33),
        compute_season_bvaa("Elly De La Cruz",   +6.91, +2.74, -0.02, -0.99),
        compute_season_bvaa("Jazz Chisholm Jr.", -1.19, +1.69, -0.04, -1.91),
        compute_season_bvaa("Jose Altuve",       -1.58, -1.05, -0.04, -0.93),
        compute_season_bvaa("Freddie Freeman",   -3.34, +0.12, -0.07, -1.33),
    ]
    print_leaderboard(players_2025)

    # 4. Monte Carlo
    print("[4] Monte Carlo — 10,000 Simulated Seasons")
    print(f"\n  {'Player':<22} {'E[BVAA]':>8} {'SD':>6} {'90% CI':>18} {'P(>0)':>7}")
    print("  " + "-" * 65)
    for name, mu, opps in [
        ("Bobby Witt Jr.",  +0.095, 425),
        ("Elly De La Cruz", +0.086, 401),
        ("Freddie Freeman", -0.046, 384),
    ]:
        sim = monte_carlo_bvaa(mu, opps, 10000, seed=42)
        ci  = f"[{sim['ci_90_lo']:+.2f}, {sim['ci_90_hi']:+.2f}]"
        print(f"  {name:<22} {sim['expected_bvaa']:>+8.3f} "
              f"{sim['std_dev']:>6.3f} {ci:>18} {sim['pct_seasons_positive']:>6.1f}%")

    # 5. Shrinkage
    print("\n[5] Regression to Mean")
    print(f"\n  {'Player / Component':<30} {'Observed':>9} {'Shrunk':>9} {'n':>5}")
    print("  " + "-" * 57)
    for label, obs, comp, n in [
        ("Bobby Witt Jr. — ADV",  +8.38, "bvaa_adv", 89),
        ("Elly De La Cruz — SB",  +2.74, "bvaa_sb",  45),
        ("Jose Altuve — SB",      -1.05, "bvaa_sb",  16),
    ]:
        shrunk = regress_to_mean(obs, comp, n)
        print(f"  {label:<30} {obs:>+9.3f} {shrunk:>+9.3f} {n:>5}")
    print()
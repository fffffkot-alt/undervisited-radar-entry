#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes
{"ranked": [...]} with at most 10 eligible game ids (visits < 25,000),
likeliest breakout first. A breakout is an eligible game reaching 100,000
visits within 30 days after the snapshot.

Method: 22 per-game features (log level, log-slope of daily visits and its
fit quality, acceleration, favorites rate, session length, age, a 30-day
exponential-growth projection, platform drift) scored by the mean of three
small tree ensembles (GradientBoosting 150 + ExtraTrees 50 + RandomForest 30)
fitted on the 12 public practice snapshots and stored in model.json next to
this file. Games aged 60+ days never break out in practice, so they are
never picked. The list length adapts to the expected number of breakouts
(sum of probabilities, clamped to [2, 10]). When the whole platform is
flat (week drift and median eligible slope both low), nothing is breaking
out anywhere, so the answer is the empty list.

Standard library only. Deterministic: same input bytes give same output
bytes. Invocation: `python3 main.py` reads every *.in file in
$MAKEFUN_INPUT_DIR (default /input) and writes <id>.out to
$MAKEFUN_OUTPUT_DIR (default /output); `python3 main.py in.json out.json`
processes a single file instead.
"""

import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ELIGIBLE_VISITS = 25000
MAX_AGE = 60
MAX_PICKS = 10
GATE_WK_SLOPE = 0.010
GATE_WK_MED = -0.011


def _ols_slope(xs, ys):
    """Least-squares slope of ys on xs (closed form, no numpy)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def game_features(game, wk_slope, wk_med):
    """The 22 features, in the order model.json lists them."""
    d = [max(0, int(v)) for v in game["daily_visits"]]
    n = len(d)
    logs = [math.log(v + 1) for v in d]

    # Log-slope over active days, plus its R^2.
    idx = [j for j, v in enumerate(d) if v > 0]
    if len(idx) >= 3:
        xs = [float(j) for j in idx]
        ys = [logs[j] for j in idx]
        slope = _ols_slope(xs, ys)
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        pred = [my + slope * (x - mx) for x in xs]
        ss_res = sum((y - p) ** 2 for y, p in zip(ys, pred))
        ss_tot = sum((y - my) ** 2 for y in ys)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    elif len(idx) >= 2:
        slope = (logs[idx[-1]] - logs[idx[0]]) / max(1, idx[-1] - idx[0])
        r2 = 0.0
    else:
        slope = 0.0
        r2 = 0.0

    # Log-slope over the last 7 days.
    last7_logs = logs[-7:]
    slope7 = _ols_slope([float(j) for j in range(len(last7_logs))], last7_logs)

    last3 = sum(d[-3:]) / min(3, n)
    last7 = sum(d[-7:]) / min(7, n)
    first7 = sum(d[:7]) / min(7, n)
    diffs = [logs[j + 1] - logs[j] for j in range(n - 1)]
    acc = (sum(diffs[-3:]) / min(3, len(diffs))
           - sum(diffs[:3]) / min(3, len(diffs))) if diffs else 0.0
    inc = (sum(1 for a, b in zip(d, d[1:]) if b > a) / (n - 1)) if n > 1 else 0.0
    mean_d = sum(d) / n if n else 0.0
    cv = (math.sqrt(sum((v - mean_d) ** 2 for v in d) / n) / mean_d) if mean_d > 0 else 0.0

    visits = max(1, int(game["visits"]))
    fav = float(game["favorites"]) / visits
    log_fav = math.log(fav + 0.005)
    log_sess = math.log(max(0.1, float(game["avg_session_min"])))
    s = min(max(slope, 0.0), 0.30)
    if s > 1e-6:
        proj30 = last3 * (math.exp(s * 30) - 1) / (math.exp(s) - 1)
    else:
        proj30 = 30 * last3

    return {
        "log_last3": math.log(last3 + 1),
        "slope": slope,
        "slope7": slope7,
        "r2": r2,
        "inc": inc,
        "acc": acc,
        "cv": cv,
        "log_fav": log_fav,
        "log_sess": log_sess,
        "log_age": math.log(max(1, int(game["days_since_release"]))),
        "log_visits": math.log(visits),
        "log_proj": math.log(proj30 + 1),
        "log_ratio7": math.log((last7 + 1) / (first7 + 1)),
        "ratio_last3": math.log(d[-1] + 1) - math.log(last3 + 1),
        "wk_slope": wk_slope,
        "wk_med": wk_med,
        "log_last": math.log(d[-1] + 1),
        "log_l37": math.log((last3 + 1) / (last7 + 1)),
        "active": float(sum(1 for v in d if v > 0)),
        "spike": math.log(max(max(d), 1) / max(1.0, last3)),
        "slope_fav": slope * log_fav,
        "slope_sess": slope * log_sess,
    }


def load_model():
    with open(os.path.join(HERE, "model.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _tree_value(tree, x):
    left, right, feat, thr, val = tree
    node = 0
    while left[node] != -1:
        node = left[node] if x[feat[node]] <= thr[node] else right[node]
    return val[node]


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def score(model, feats):
    x = [feats[k] for k in model["features"]]
    gbm = model["gbm"]
    raw = gbm["init"] + gbm["lr"] * sum(_tree_value(t, x) for t in gbm["trees"])
    p_gbm = _sigmoid(raw)
    p_et = sum(_tree_value(t, x) for t in model["et"]["trees"]) / len(model["et"]["trees"])
    p_rf = sum(_tree_value(t, x) for t in model["rf"]["trees"]) / len(model["rf"]["trees"])
    return (p_gbm + p_et + p_rf) / 3.0


def rank_snapshot(model, snapshot):
    games = snapshot.get("games", [])
    eligible = [g for g in games
                if int(g["visits"]) < ELIGIBLE_VISITS and g.get("daily_visits")]

    # Platform drift: OLS slope of log(total daily visits + 1) over the
    # snapshot window, totals over every game in the snapshot.
    n_days = len(eligible[0]["daily_visits"]) if eligible else 0
    if eligible and n_days:
        totals = [sum(int(g["daily_visits"][j]) for g in games
                      if len(g.get("daily_visits") or []) > j)
                  for j in range(n_days)]
        wk_slope = _ols_slope([float(j) for j in range(n_days)],
                              [math.log(t + 1) for t in totals])
    else:
        wk_slope = 0.0

    # First pass: per-game slope, to get the median eligible-game slope.
    first = {}
    for g in eligible:
        first[g["id"]] = game_features(g, wk_slope, 0.0)
    slopes = sorted(f["slope"] for f in first.values())
    wk_med = statistics.median(slopes) if slopes else 0.0

    # Empty-list gate: a flat platform week means no breakouts anywhere.
    if wk_slope < GATE_WK_SLOPE and wk_med < GATE_WK_MED:
        return []

    scored = []
    for g in eligible:
        if int(g["days_since_release"]) >= MAX_AGE:
            continue
        feats = first[g["id"]]
        feats["wk_med"] = wk_med
        scored.append((score(model, feats), str(g["id"])))
    if not scored:
        return []

    expected = sum(p for p, _ in scored)
    k = max(2, min(MAX_PICKS, int(round(expected))))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:k]]


def process_file(model, in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    ranked = rank_snapshot(model, snapshot)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


def main(argv):
    model = load_model()
    if len(argv) >= 3:
        process_file(model, argv[1], argv[2])
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(model, os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

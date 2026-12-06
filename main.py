#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (JSON) per case from /input/<id>.in (or a path given on the
command line) and writes {"ranked": [...]} to /output/<id>.out: at most 10
eligible game ids (visits < 25,000), likeliest breakout first.

Method (fitted on the 12 public practice snapshots, leave-one-snapshot-out
mean NDCG 0.743, 12/12 practice cases passing the 0.4 bar):
  * Per-game features from the 8 snapshot fields only: recent level
    (log mean of last 3 / last 7 daily visits), log-linear growth slope of
    log(daily+1) over the game's active days and over the last 7 days, fit
    quality (R^2, share of rising days, acceleration), spike ratio,
    favorites rate and session length (staying-power signals), age and
    total visits, and an exponential-growth projection of the next 30 days.
  * Week-kind features: platform drift (log-linear slope of the whole
    platform's daily visits) and the median eligible-game slope. A week
    whose platform is flat-to-falling on both measures is a no-breakout
    week: the answer is the empty list (an empty list scores 1 there and
    any pick scores 0).
  * An ensemble of three small tree models (gradient boosting, extra
    trees, random forest; weights in model.json) scores each eligible
    game under 60 days old -- no game aged 60+ broke out in any of the
    12 practice snapshots (0/863). The list length adapts to the
    expected number of breakouts: k = round(sum of probabilities),
    clamped to [2, 10], because the NDCG denominator grows with the
    list length, so short precise lists win on quiet weeks and full
    lists win on viral weeks.

Pure standard library, deterministic (no randomness, no clock, ties
broken by game id), no network. See BUILD_NOTE.md for the validation.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------- model

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load_model():
    with open(os.path.join(_HERE, "model.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        _MODEL = _load_model()
    return _MODEL


def _tree_value(tree, x):
    """Walk one exported sklearn tree (parallel lists) to its leaf value."""
    left, right, feat, thr, val = tree
    node = 0
    while left[node] != -1:
        if x[feat[node]] <= thr[node]:
            node = left[node]
        else:
            node = right[node]
    return val[node]


def _sigmoid(z):
    if z < -30.0:
        return 0.0
    if z > 30.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def predict_prob(model, x):
    """Mean breakout probability of the three exported tree ensembles."""
    gbm = model["gbm"]
    raw = gbm["init"]
    for tree in gbm["trees"]:
        raw += gbm["lr"] * _tree_value(tree, x)
    p_gbm = _sigmoid(raw)
    p_et = sum(_tree_value(t, x) for t in model["et"]["trees"]) / len(model["et"]["trees"])
    p_rf = sum(_tree_value(t, x) for t in model["rf"]["trees"]) / len(model["rf"]["trees"])
    return (p_gbm + p_et + p_rf) / 3.0


# ---------------------------------------------------------------- features

def _ols_slope_r2(xs, ys):
    """Least-squares slope and R^2 of ys on xs (plain Python, matches numpy)."""
    n = len(xs)
    if n < 2:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((v - mx) ** 2 for v in xs)
    if sxx <= 0.0:
        return 0.0, 0.0
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    slope = sxy / sxx
    inter = my - slope * mx
    ss_res = sum((b - (slope * a + inter)) ** 2 for a, b in zip(xs, ys))
    ss_tot = sum((b - my) ** 2 for b in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    return slope, r2


def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def game_features(g, wk_slope, wk_med):
    """The 22 features, in exactly the order model.json lists them."""
    d = g["daily_visits"]
    n = len(d)
    logs = [math.log(v + 1) for v in d]
    active_idx = [j for j, v in enumerate(d) if v > 0]
    if len(active_idx) >= 3:
        slope, r2 = _ols_slope_r2(
            [float(j) for j in active_idx], [logs[j] for j in active_idx]
        )
    elif len(active_idx) == 2:
        slope = (logs[active_idx[-1]] - logs[active_idx[0]]) / max(
            1, active_idx[-1] - active_idx[0]
        )
        r2 = 0.0
    else:
        slope, r2 = 0.0, 0.0
    win7 = d[-7:]
    slope7, _ = _ols_slope_r2(
        [float(j) for j in range(len(win7))], [math.log(v + 1) for v in win7]
    )
    last3 = _mean(d[-3:])
    last7 = _mean(win7)
    first7 = _mean(d[:7])
    diffs = [logs[j + 1] - logs[j] for j in range(n - 1)]
    acc = _mean(diffs[-3:]) - _mean(diffs[:3]) if len(diffs) >= 6 else 0.0
    inc = (
        sum(1 for a, b in zip(d, d[1:]) if b > a) / (n - 1) if n > 1 else 0.0
    )
    mean_d = _mean(d)
    if mean_d > 0.0:
        var = sum((v - mean_d) ** 2 for v in d) / n
        cv = math.sqrt(var) / mean_d
    else:
        cv = 0.0
    fav = g["favorites"] / max(1, g["visits"])
    log_fav = math.log(fav + 0.005)
    log_sess = math.log(max(0.1, float(g["avg_session_min"])))
    s = min(max(slope, 0.0), 0.30)
    if s > 1e-6:
        proj30 = last3 * (math.exp(s * 30.0) - 1.0) / (math.exp(s) - 1.0)
    else:
        proj30 = 30.0 * last3
    return [
        math.log(last3 + 1),                    # log_last3
        slope,                                  # slope (active days)
        slope7,                                 # slope7
        r2,                                     # log-fit R^2
        inc,                                    # share of rising days
        acc,                                    # recent acceleration
        cv,                                     # daily-visits CV
        log_fav,                                # log favorites rate
        log_sess,                               # log session length
        math.log(g["days_since_release"]),       # log_age
        math.log(g["visits"]),                  # log_visits
        math.log(proj30 + 1),                   # log_proj (30d, exp growth)
        math.log((last7 + 1) / (first7 + 1)),   # log_ratio7
        math.log(d[-1] + 1) - math.log(last3 + 1),  # ratio_last3
        wk_slope,                               # platform drift
        wk_med,                                 # median eligible slope
        math.log(d[-1] + 1),                    # log_last
        math.log((last3 + 1) / (last7 + 1)),    # log_l37
        float(sum(1 for v in d if v > 0)),      # active days
        math.log(max(d) / max(1.0, last3)),     # spike
        slope * log_fav,                        # slope x favorites
        slope * log_sess,                       # slope x session
    ]


def week_features(games, eligible):
    """Platform log-drift and median eligible-game slope for the snapshot."""
    ndays = min(len(g["daily_visits"]) for g in games) if games else 0
    totals = [
        sum(g["daily_visits"][j] for g in games) for j in range(ndays)
    ]
    xs = [float(j) for j in range(ndays)]
    ys = [math.log(v + 1) for v in totals]
    wk_slope, _ = _ols_slope_r2(xs, ys)
    slopes = []
    for g in eligible:
        d = g["daily_visits"]
        logs = [math.log(v + 1) for v in d]
        idx = [j for j, v in enumerate(d) if v > 0]
        if len(idx) >= 3:
            sl, _ = _ols_slope_r2(
                [float(j) for j in idx], [logs[j] for j in idx]
            )
        elif len(idx) == 2:
            sl = (logs[idx[-1]] - logs[idx[0]]) / max(1, idx[-1] - idx[0])
        else:
            sl = 0.0
        slopes.append(sl)
    slopes.sort()
    m = len(slopes)
    if m == 0:
        wk_med = 0.0
    elif m % 2:
        wk_med = slopes[m // 2]
    else:
        wk_med = (slopes[m // 2 - 1] + slopes[m // 2]) / 2.0
    return wk_slope, wk_med


# ---------------------------------------------------------------- ranking

# No-breakout weeks in the practice set are separated cleanly from every
# breakout week on both platform measures at once:
#   no-breakout: wk_slope in [-0.003, 0.003], wk_med in [-0.017, -0.015]
#   quiet/normal/viral: wk_slope >= 0.017, wk_med >= -0.008
# Both conditions must hold before we dare output the empty list: an empty
# list on a breakout week scores 0, so the gate is deliberately strict.
GATE_WK_SLOPE = 0.010
GATE_WK_MED = -0.011
MAX_AGE = 60  # no game aged 60+ broke out in any practice snapshot (0/863)


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") or []
    eligible = [g for g in games if g.get("visits", 0) < 25000]
    if not eligible:
        return []
    wk_slope, wk_med = week_features(games, eligible)
    if wk_slope < GATE_WK_SLOPE and wk_med < GATE_WK_MED:
        return []  # no-breakout week: empty list scores 1, any pick 0
    model = _model()
    scored = []
    for g in eligible:
        if g.get("days_since_release", 0) >= MAX_AGE:
            continue
        x = game_features(g, wk_slope, wk_med)
        scored.append((predict_prob(model, x), str(g["id"])))
    if not scored:
        return []
    total_prob = sum(p for p, _ in scored)
    k = int(round(total_prob))
    k = max(2, min(10, k, len(scored)))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:k]]


# ---------------------------------------------------------------- I/O

def _process(in_path, out_path):
    """Process one case file; on any error write an empty ranked list."""
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


def _collect_cases(argv):
    """Yield (input_path, output_path) pairs for this run."""
    if len(argv) >= 2:
        in_arg, out_arg = argv[1], argv[2] if len(argv) >= 3 else None
        if os.path.isdir(in_arg):
            in_dir = in_arg
            out_dir = out_arg or os.environ.get("OUTPUT_DIR", "/output")
            for name in sorted(os.listdir(in_dir)):
                if name.endswith(".in"):
                    stem = name[:-3]
                    yield os.path.join(in_dir, name), os.path.join(
                        out_dir, stem + ".out"
                    )
            return
        out_path = out_arg
        if out_path is None:
            stem = os.path.splitext(os.path.basename(in_arg))[0]
            out_path = os.path.join(
                os.environ.get("OUTPUT_DIR", "/output"), stem + ".out"
            )
        yield in_arg, out_path
        return
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            stem = name[:-3]
            yield os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out")


def main(argv):
    for in_path, out_path in _collect_cases(argv):
        _process(in_path, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

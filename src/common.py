# -*- coding: utf-8 -*-
"""Shared settings and helpers: data loading, the chronological split, the detector (Table 8), threshold
calibration with a hard false-alarm cap, the rule search, and exact binomial intervals."""
import os
import numpy as np, pandas as pd

DATA = os.environ.get('JCDE_DATA', 'data/PROJECT1.csv')     # confidential production records (not distributed)
RES = os.environ.get('JCDE_RESULTS', 'results')
os.makedirs(RES, exist_ok=True)
RNG = 42
TAU = 0.38                          # engineering control limit on the quality index (scaled units)
QUALITY, CONSTANT = 'PARA39', 'PARA16'
TRAIN_FRACTION = 0.70
# Medians used to fill the 211 missing cells: 'train' (training period only, the reported analysis) or
# 'full' (whole record, as in the first revision; kept only to reproduce that comparison).
IMPUTE = os.environ.get('JCDE_IMPUTE', 'train')

# rule search (Section 3.4, Table 8)
GRID = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60]
N_DRIVERS, ALARM_MAX, PREC_MULT, MIN_ALARMS = 5, 0.05, 2.0, 50


def out(name):
    return os.path.join(RES, name)


def load():
    """Return X, y (excursion indicator), yv (quality index), feature names, n, cut (end of training period)."""
    df = pd.read_csv(DATA)
    yv = df[QUALITY].values
    y = (yv > TAU).astype(int)
    X = df.drop(columns=[QUALITY, CONSTANT])
    n = len(X)
    cut = int(n * TRAIN_FRACTION)
    X = X.fillna((X.iloc[:cut] if IMPUTE == 'train' else X).median())
    return X, y, yv, list(X.columns), n, cut


def make_detector():
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                             random_state=RNG, n_jobs=4, verbose=-1)


def make_xgb_detector():
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                        reg_lambda=1.0, random_state=RNG, n_jobs=4, tree_method='hist')


# ---------- upper-tail thresholds with a hard cap on training false alarms ----------
def cap_threshold(v_normal, k):
    """Threshold t such that at most k of the training normal values satisfy v > t.

    t is the (k+1)-th largest training normal value; tied values fall below the threshold, so the
    training false-alarm count never exceeds k."""
    s = np.sort(np.asarray(v_normal))[::-1]
    return -np.inf if k >= len(s) else float(s[int(k)])


def budget_threshold(v_normal, a):
    """Threshold for a nominal training false-alarm rate a: at most floor(a * N) training false alarms."""
    return cap_threshold(v_normal, int(np.floor(a * len(v_normal) + 1e-9)))


# ---------- rule search (shared by steps 2 and 4) ----------
def rule_direction(Xtr, f, isT, isN):
    """+1 (upper tail) if the type's training mean exceeds that of training normal production, else -1."""
    return 1 if Xtr[f].values[isT].mean() > Xtr[f].values[isN].mean() else -1


def apply_rule(rule, data):
    m = np.ones(len(data), bool)
    for f, (sg, th) in rule.items():
        m &= (data[f].values >= th) if sg > 0 else (data[f].values <= th)
    return m


def search_rule(Xtr, ytr, isT, drivers, alarm_max=ALARM_MAX, prec_min=None, min_alarms=MIN_ALARMS, grid=GRID):
    """Exhaustive one- and two-variable threshold conjunctions over a type's leading drivers.

    Direction of every inequality: sign of the type's mean displacement from training normal production.
    Thresholds: tail quantiles of training normal production on the grid. Objective: training recall of
    the target type; constraints: training false-alarm rate <= alarm_max, precision >= prec_min,
    at least min_alarms alarms; ties: fewer alarms."""
    isN = ytr == 0
    if prec_min is None:
        prec_min = PREC_MULT * ytr.mean()
    def thr(f, sg, q):
        v = Xtr[f].values[isN]
        return float(np.quantile(v, 1 - q)) if sg > 0 else float(np.quantile(v, q))
    def mask(f, sg, th):
        return (Xtr[f].values >= th) if sg > 0 else (Xtr[f].values <= th)
    sgn = {f: rule_direction(Xtr, f, isT, isN) for f in drivers}
    cands = []
    for i, f1 in enumerate(drivers):
        for q1 in grid:
            t1 = thr(f1, sgn[f1], q1); m1 = mask(f1, sgn[f1], t1)
            cands.append(({f1: (sgn[f1], t1)}, m1))
            for f2 in drivers[i + 1:]:
                for q2 in grid:
                    t2 = thr(f2, sgn[f2], q2)
                    cands.append(({f1: (sgn[f1], t1), f2: (sgn[f2], t2)}, m1 & mask(f2, sgn[f2], t2)))
    best = None
    for rule, m in cands:
        a = m[isN].mean(); prec = ytr[m].mean() if m.sum() else 0.0; rec = m[isT].mean()
        if a > alarm_max or prec < prec_min or m.sum() < min_alarms:
            continue
        key = (rec, -int(m.sum()))
        if best is None or key > best['key']:
            best = {'key': key, 'rule': rule, 'train_alarm_rate': float(a), 'train_precision': float(prec),
                    'train_type_recall': float(rec)}
    return best


# ---------- exact binomial interval ----------
def clopper_pearson(x, n, level=0.95):
    from scipy.stats import beta
    a = 1 - level
    lo = 0.0 if x == 0 else float(beta.ppf(a / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - a / 2, x + 1, n - x))
    return [lo, hi]

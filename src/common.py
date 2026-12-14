# -*- coding: utf-8 -*-
"""Shared settings: data loading, the chronological split, and the detector configuration (Table 8)."""
import os
import numpy as np, pandas as pd

DATA = os.environ.get('JCDE_DATA', 'data/PROJECT1.csv')     # confidential production records (not distributed)
RES = os.environ.get('JCDE_RESULTS', 'results')
os.makedirs(RES, exist_ok=True)
RNG = 42
TAU = 0.38                          # engineering control limit on the quality index (scaled units)
QUALITY, CONSTANT = 'PARA39', 'PARA16'
TRAIN_FRACTION = 0.70
# Medians used to fill the 211 missing cells: 'full' (whole record) reproduces the reported results;
# 'train' (training period only) reproduces the imputation check stated in Section 4.
IMPUTE = os.environ.get('JCDE_IMPUTE', 'full')


def out(name):
    return os.path.join(RES, name)


def load():
    """Return X, y (excursion indicator), yv (quality index), feature names, n, cut (end of training period).

    Records are in chronological order; the first 70% form the training period. Missing values are
    replaced by column medians of the whole record (IMPUTE='full') or of the training period (IMPUTE='train').
    """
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

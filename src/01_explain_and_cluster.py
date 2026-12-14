#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 1 - leakage-free explanations and the excursion taxonomy.

Reproduces Tables 1-3 and the training-period quantities used in Sections 5.1-5.3.
Input : the production records (CSV), path from JCDE_DATA (default data/PROJECT1.csv)
Output: results/ (Shapley vectors, type labels, out-of-fold scores, part1.json)
"""
import os, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import shap
from sklearn.model_selection import StratifiedKFold
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import kruskal
from collections import Counter

from common import out, load, make_detector as mk, make_xgb_detector as mkx, RNG

rs = np.random.RandomState(0)
OUT = {}
X, y, yv, feat, n, cut = load()
Xtr, Xte = X.iloc[:cut], X.iloc[cut:]; ytr, yte = y[:cut], y[cut:]; yvtr = yv[:cut]
A_tr = np.where(ytr == 1)[0]; A_te = np.where(yte == 1)[0] + cut
OUT.update(n_train=int(cut), n_test=int(n - cut), exc_train=int(len(A_tr)), exc_test=int(len(A_te)))

# ---------- 1) temporal-safe explanations ----------
def oof_within_train(maker, interventional=False):
    """5-fold cross-fitting inside the training period; returns excursion Shapley vectors and OOF scores."""
    sv = np.zeros((cut, len(feat))); pred = np.zeros(cut)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=RNG).split(Xtr, ytr):
        m = maker().fit(Xtr.iloc[tr], yvtr[tr]); pred[te] = m.predict(Xtr.iloc[te]); ia = te[ytr[te] == 1]
        if interventional:
            bg = Xtr.iloc[tr][ytr[tr] == 0].sample(500, random_state=RNG)
            ex = shap.TreeExplainer(m, data=shap.maskers.Independent(bg, max_samples=500), feature_perturbation='interventional')
        else:
            ex = shap.TreeExplainer(m)                # exact tree-path-dependent
        sv[ia] = ex.shap_values(Xtr.iloc[ia])
    return sv[A_tr], pred

SV_tr, pred_tr_oof = oof_within_train(mk)
m_full = mk().fit(Xtr, yvtr); pred_te = m_full.predict(Xte)       # held-out explained by the full-training model
SV_te = shap.TreeExplainer(m_full).shap_values(Xte.iloc[A_te - cut])
for name, arr in [('SV_tr', SV_tr), ('SV_te', SV_te), ('pred_tr_oof', pred_tr_oof), ('pred_te', pred_te)]:
    np.save(out(name + '.npy'), arr)
print('explanations: train', SV_tr.shape, 'test', SV_te.shape)

# ---------- 2) cluster-count selection on the training period (Table 1) ----------
def boot_ari(Z, k, B=50):
    base = KMeans(k, n_init=20, random_state=RNG).fit_predict(Z); a = []
    for b in range(B):
        idx = rs.choice(len(Z), len(Z))
        a.append(adjusted_rand_score(base, KMeans(k, n_init=10, random_state=b).fit(Z[idx]).predict(Z)))
    return base, float(np.mean(a)), float(np.std(a))

def gap_stat(Z, k, Bref=20):
    def wk(Zz, lab): return sum(((Zz[lab == c] - Zz[lab == c].mean(0)) ** 2).sum() for c in np.unique(lab))
    lab = KMeans(k, n_init=10, random_state=RNG).fit_predict(Z); w = np.log(wk(Z, lab)); refs = []
    lo, hi = Z.min(0), Z.max(0)
    for b in range(Bref):
        Zr = rs.uniform(lo, hi, Z.shape); refs.append(np.log(wk(Zr, KMeans(k, n_init=5, random_state=b).fit_predict(Zr))))
    return float(np.mean(refs) - w), float(np.std(refs) * np.sqrt(1 + 1 / Bref))

ksel = []
for k in [2, 3, 4, 5, 6]:
    lab, m, s = boot_ari(SV_tr, k); g, gs = gap_stat(SV_tr, k)
    sil = [silhouette_score(SV_tr[idx], KMeans(k, n_init=10, random_state=b).fit_predict(SV_tr[idx]))
           for b, idx in enumerate([rs.choice(len(SV_tr), len(SV_tr)) for _ in range(30)])]
    ksel.append({'k': k, 'ARI': m, 'ARI_sd': s, 'silhouette': float(silhouette_score(SV_tr, lab)),
                 'sil_boot_mean': float(np.mean(sil)), 'sil_boot_sd': float(np.std(sil)),
                 'CH': float(calinski_harabasz_score(SV_tr, lab)), 'gap': g, 'gap_sd': gs})
OUT['k_selection'] = ksel; print(pd.DataFrame(ksel).round(3).to_string(index=False))

# ---------- 3) taxonomy on the training period, assignment of the held-out period ----------
km = KMeans(3, n_init=20, random_state=RNG).fit(SV_tr); j28 = feat.index('PARA28')
order = np.argsort([SV_tr[km.labels_ == c, j28].mean() for c in range(3)])   # Type 0 = lowest PARA28 contribution
remap = {order[0]: 0, order[1]: 1, order[2]: 2}
lab_tr = np.array([remap[c] for c in km.labels_]); lab_te = np.array([remap[c] for c in km.predict(SV_te)])
lab_te_ind = KMeans(3, n_init=20, random_state=RNG).fit_predict(SV_te)
b = [adjusted_rand_score(lab_te[idx], KMeans(3, n_init=10, random_state=RNG).fit_predict(SV_te[idx]))
     for idx in [rs.choice(len(SV_te), len(SV_te)) for _ in range(200)]]
OUT['temporal_transfer'] = {'ARI': float(adjusted_rand_score(lab_te, lab_te_ind)), 'ARI_sd': float(np.std(b)),
                            'train_sizes': [int((lab_tr == c).sum()) for c in range(3)],
                            'test_sizes': [int((lab_te == c).sum()) for c in range(3)]}
np.save(out('lab_tr.npy'), lab_tr); np.save(out('lab_te.npy'), lab_te)
print('temporal transfer:', OUT['temporal_transfer'])
pd.DataFrame(SV_tr, columns=feat).groupby(lab_tr).mean().to_csv(out('type_profiles_train.csv'))

def pseudoF(Z, lab):
    k = len(np.unique(lab)); grand = Z.mean(0)
    ssb = sum((lab == c).sum() * ((Z[lab == c].mean(0) - grand) ** 2).sum() for c in np.unique(lab))
    ssw = sum(((Z[lab == c] - Z[lab == c].mean(0)) ** 2).sum() for c in np.unique(lab))
    return (ssb / (k - 1)) / (ssw / (len(Z) - k))
F0 = pseudoF(SV_tr, lab_tr); Fp = [pseudoF(SV_tr, rs.permutation(lab_tr)) for _ in range(999)]
OUT['permanova'] = {'pseudoF': float(F0), 'p': float((np.sum(np.array(Fp) >= F0) + 1) / 1000)}
pair = {}
for a_, b_ in [(0, 1), (0, 2), (1, 2)]:
    mk_ = np.isin(lab_tr, [a_, b_]); Z = SV_tr[mk_]; l = lab_tr[mk_]; F0p = pseudoF(Z, l)
    Fpp = [pseudoF(Z, rs.permutation(l)) for _ in range(999)]
    pair[f'{a_}v{b_}'] = float((np.sum(np.array(Fpp) >= F0p) + 1) / 1000)
OUT['permanova_pairwise_p'] = pair; print('PERMANOVA:', OUT['permanova'], pair)

sev = yvtr[A_tr]
OUT['severity'] = {f'T{c}': {'median': float(np.median(sev[lab_tr == c])), 'q1': float(np.percentile(sev[lab_tr == c], 25)),
                             'q3': float(np.percentile(sev[lab_tr == c], 75))} for c in range(3)}
OUT['severity']['p_T0_T1'] = float(kruskal(sev[lab_tr == 0], sev[lab_tr == 1]).pvalue)
OUT['severity']['p_all'] = float(kruskal(*[sev[lab_tr == c] for c in range(3)]).pvalue)

# ---------- 4) neutral probe (Equation (7)) and the explanation-free external criterion ----------
neu = {}
for eps in [0.002, 0.005, 0.01, 0.02]:
    for name, mask in [('abs', np.abs(SV_tr[:, j28]) < eps), ('nonpos', SV_tr[:, j28] <= eps)]:
        neu[f'{name}_{eps}'] = {'n': int(mask.sum()), 'frac': float(mask.mean()),
                                'purity': float(max(Counter(lab_tr[mask]).values()) / mask.sum()),
                                'in_T0': float(np.mean(lab_tr[mask] == 0))}
OUT['neutral_train'] = neu
p90 = np.quantile(Xtr['PARA28'].values[ytr == 0], 0.90); raw_cam = Xtr['PARA28'].values[A_tr] < p90
Xa = StandardScaler().fit(Xtr).transform(Xtr.iloc[A_tr])
lab_f = KMeans(3, n_init=20, random_state=RNG).fit_predict(Xa)
lab_s = KMeans(3, n_init=20, random_state=RNG).fit_predict(pred_tr_oof[A_tr].reshape(-1, 1))
def pur(l, m): return float(max(Counter(l[m]).values()) / m.sum())
OUT['external_raw_criterion'] = {'p90_PARA28_normal': float(p90), 'n_raw_camouflaged': int(raw_cam.sum()), 'frac': float(raw_cam.mean()),
                                 'purity_SHAP': pur(lab_tr, raw_cam), 'purity_feature': pur(lab_f, raw_cam), 'purity_score': pur(lab_s, raw_cam),
                                 'share_in_T0': float(np.mean(lab_tr[raw_cam] == 0)), 'T0_frac_raw_cam': float(np.mean(raw_cam[lab_tr == 0]))}
print('external raw criterion:', OUT['external_raw_criterion'])
_, aS, sS = boot_ari(SV_tr, 3); _, aF, sF = boot_ari(Xa, 3); _, aC, sC = boot_ari(pred_tr_oof[A_tr].reshape(-1, 1), 3)
OUT['space_comparison_train'] = {'SHAP': [aS, sS], 'feature': [aF, sF], 'score': [aC, sC]}
print('spaces (Table 2):', OUT['space_comparison_train'])

# ---------- 5) robustness (Table 3): interventional Shapley, XGBoost, Ward ----------
SV_int, _ = oof_within_train(mk, interventional=True); lab_int = KMeans(3, n_init=20, random_state=RNG).fit_predict(SV_int)
SV_x, _ = oof_within_train(mkx); lab_x = KMeans(3, n_init=20, random_state=RNG).fit_predict(SV_x)
lab_w = AgglomerativeClustering(3, linkage='ward').fit_predict(SV_tr)
def ari_sd(a, b_):
    return [float(adjusted_rand_score(a, b_)),
            float(np.std([adjusted_rand_score(a[i], b_[i]) for i in [rs.choice(len(a), len(a)) for _ in range(200)]]))]
OUT['robustness'] = {'interventional_vs_pathdep': ari_sd(lab_tr, lab_int), 'xgboost': ari_sd(lab_tr, lab_x), 'ward': ari_sd(lab_tr, lab_w)}
print('robustness:', OUT['robustness'])
json.dump(OUT, open(out('part1.json'), 'w'), indent=1); print('saved', out('part1.json'))

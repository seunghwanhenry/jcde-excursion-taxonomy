#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 3 - severity test, raw profiles, one-sided bounds, confidence intervals, paired matched-budget
differences, and Figures 2-6. Requires the outputs of steps 1 and 2."""
import os, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.stats import kruskal
from collections import Counter
from common import out, load, RNG, RES

plt.rcParams['font.family'] = 'DejaVu Sans'
FIG = os.path.join(RES, 'figures'); os.makedirs(FIG, exist_ok=True)
rs = np.random.RandomState(2)
X, y, yv, feat, n, cut = load()
Xtr, Xte = X.iloc[:cut], X.iloc[cut:]; ytr, yte = y[:cut], y[cut:]
SV_tr = np.load(out('SV_tr.npy')); SV_te = np.load(out('SV_te.npy'))
lab_tr = np.load(out('lab_tr.npy')); lab_te = np.load(out('lab_te.npy'))
pred_tr = np.load(out('pred_tr_oof.npy')); pred_te = np.load(out('pred_te.npy'))
A_tr = np.where(ytr == 1)[0]; A_te = np.where(yte == 1)[0]; N_tr = ytr == 0; N_te = yte == 0
P1 = json.load(open(out('part1.json'))); P2 = json.load(open(out('part2.json'))); OUT = {}
j28 = feat.index('PARA28')

# ---- severity (Section 5.4) and raw profiles (Table 4), training period ----
sev = yv[:cut][A_tr]
OUT['severity_train'] = {**{f'T{c}': [float(np.median(sev[lab_tr == c])), float(np.percentile(sev[lab_tr == c], 25)),
                                      float(np.percentile(sev[lab_tr == c], 75))] for c in range(3)},
                         'p_T0_T1': float(kruskal(sev[lab_tr == 0], sev[lab_tr == 1]).pvalue),
                         'p_all': float(kruskal(*[sev[lab_tr == c] for c in range(3)]).pvalue)}
top = ['PARA28', 'PARA23', 'PARA25', 'PARA20', 'PARA6', 'PARA24']; rows = []
for c in range(3):
    m = lab_tr == c
    rows.append([f'Type {c}', int(m.sum())] + [f'{Xtr[f].values[A_tr][m].mean():.3f} ± {Xtr[f].values[A_tr][m].std():.3f}' for f in top])
rows.append(['Normal', int(N_tr.sum())] + [f'{Xtr[f].values[N_tr].mean():.3f} ± {Xtr[f].values[N_tr].std():.3f}' for f in top])
OUT['raw_profiles_train'] = {'cols': top, 'rows': rows}

# ---- neutral-probe sweep, both definitions, both periods (Table 3) ----
sweep = {}
for eps in [0.002, 0.005, 0.01, 0.02]:
    for nm, S, L in [('train', SV_tr, lab_tr), ('test', SV_te, lab_te)]:
        for d, mask in [('nonpos', S[:, j28] <= eps), ('abs', np.abs(S[:, j28]) < eps)]:
            sweep[f'{nm}_{d}_{eps}'] = [int(mask.sum()), float(mask.mean()), float(max(Counter(L[mask]).values()) / max(mask.sum(), 1))]
OUT['neutral_sweep'] = sweep
p90 = np.quantile(Xtr['PARA28'].values[N_tr], 0.90); cam_te = Xte['PARA28'].values[A_te] < p90
OUT['external_test'] = {'frac': float(cam_te.mean()), 'share_T0': float(np.mean(lab_te[cam_te] == 0)),
                        'T0_frac_cam': float(np.mean(cam_te[lab_te == 0]))}

# ---- one-sided separation KS+ on the held-out period (Corollary 2, Section 5.6) ----
def ksplus(vt, v0):
    cs = np.quantile(np.concatenate([vt, v0]), np.linspace(0, 1, 2001))
    return float(max((vt >= c).mean() - (v0 >= c).mean() for c in cs))
ks = {}
for nm, v in [('chart', Xte['PARA28'].values), ('score', pred_te)]:
    for t in range(3):
        T = A_te[lab_te == t]; k0 = ksplus(v[T], v[N_te]); bs = [ksplus(v[T][rs.choice(len(T), len(T))], v[N_te]) for _ in range(200)]
        ks[f'{nm}_T{t}'] = [k0, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
OUT['ks_plus_test'] = ks

# ---- single instruments with intervals and paired matched-budget differences (Tables 5 and 7) ----
D = pd.read_csv(out('design_enum_temporal.csv')); OUT['rules'] = P2['rules']
def rule_mask(rule, data):
    m = np.ones(len(data), bool)
    for f, (sg, th) in rule.items(): m &= (data[f].values >= th) if sg > 0 else (data[f].values <= th)
    return m
rules = {t: {f: (v[0], v[1]) for f, v in P2['rules'][f'T{t}']['rule'].items()} for t in range(3)}
chart_te = Xte['PARA28'].values >= np.quantile(Xtr['PARA28'].values[N_tr], 0.99)
score_te = lambda a: pred_te >= np.quantile(pred_tr[N_tr], 1 - a)
masks = {'chart1': chart_te, 'rule_T2': rule_mask(rules[2], Xte), 'rule_T1': rule_mask(rules[1], Xte),
         'rule_T0': rule_mask(rules[0], Xte), 'score3': score_te(0.03)}
def ev(m):
    am = m[A_te]; r = {'alarm': float(m.mean()), 'prec': float(yte[m].mean()) if m.sum() else 0, 'all': float(am.mean())}
    for c in range(3): r[f'T{c}'] = float(am[lab_te == c].mean())
    r['worst'] = min(r[f'T{c}'] for c in range(3)); return r
def ci(m, B=1000):
    res = {k: [] for k in ['all', 'T0', 'T1', 'T2', 'worst']}
    for _ in range(B):
        idx = rs.choice(len(A_te), len(A_te)); am = m[A_te[idx]]; l = lab_te[idx]
        r = [am[l == c].mean() if (l == c).sum() else np.nan for c in range(3)]
        res['all'].append(am.mean()); res['worst'].append(np.nanmin(r))
        for c in range(3): res[f'T{c}'].append(r[c])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in res.items()}
OUT['single_test'] = {k: {**ev(m), 'ci': ci(m)} for k, m in masks.items()}
def paired(mA, mB, B=1000):
    d_w, d_a = [], []
    for _ in range(B):
        idx = rs.choice(len(A_te), len(A_te)); l = lab_te[idx]; a = mA[A_te[idx]]; b = mB[A_te[idx]]
        ra = [a[l == c].mean() if (l == c).sum() else np.nan for c in range(3)]
        rb = [b[l == c].mean() if (l == c).sum() else np.nan for c in range(3)]
        d_w.append(np.nanmin(ra) - np.nanmin(rb)); d_a.append(a.mean() - b.mean())
    return {'d_worst': [float(np.mean(d_w)), float(np.percentile(d_w, 2.5)), float(np.percentile(d_w, 97.5))],
            'd_all': [float(np.mean(d_a)), float(np.percentile(d_a, 2.5)), float(np.percentile(d_a, 97.5))]}
pairs = {}
for name, keys in [('rule_T2+score3', ['rule_T2', 'score3']), ('rule_T0+score3', ['rule_T0', 'score3']),
                   ('chart1+rule_T0+score3', ['chart1', 'rule_T0', 'score3']), ('chart1+rule_T2', ['chart1', 'rule_T2']),
                   ('rule_T1+rule_T0', ['rule_T1', 'rule_T0'])]:
    mU = np.zeros(len(Xte), bool)
    for k in keys: mU |= masks[k]
    a_tr = float(D[D.design == '+'.join(keys)].train_alarm_rate.iloc[0]); mS = score_te(a_tr)
    pairs[name] = {'union': ev(mU), 'matched_score': ev(mS), 'paired': paired(mU, mS)}
OUT['matched_pairs'] = pairs
for k, v in pairs.items():
    print(k, '| union worst', round(v['union']['worst'], 3), 'matched', round(v['matched_score']['worst'], 3),
          '| delta worst', [round(x, 3) for x in v['paired']['d_worst']], 'delta all', [round(x, 3) for x in v['paired']['d_all']])
json.dump(OUT, open(out('part3.json'), 'w'), indent=1, default=float)

# ================= Figures 2-6 =================
C = ['#C0392B', '#2471A3', '#7F8C8D']; L = ['Type 0 (electrically silent)', 'Type 1', 'Type 2']
# Figure 2: mean explanation profiles (training period)
prof = pd.DataFrame(SV_tr, columns=feat).groupby(lab_tr).mean(); sel = prof.abs().mean().sort_values(ascending=False).head(9).index
plt.figure(figsize=(10, 3.4), dpi=220); sns.heatmap(prof[sel], cmap='RdBu_r', center=0, annot=True, fmt='.3f', cbar_kws={'label': 'mean Shapley value'})
plt.yticks([0.5, 1.5, 2.5], [f'Type {c} (n={int((lab_tr == c).sum())})' for c in range(3)], rotation=0); plt.xlabel('')
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig2_type_profiles.png'), bbox_inches='tight'); plt.close()
# Figure 3: embeddings (training period)
ps = PCA(2, random_state=RNG).fit_transform(SV_tr); pf = PCA(2, random_state=RNG).fit_transform(StandardScaler().fit(Xtr).transform(Xtr.iloc[A_tr]))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), dpi=220)
for k, (P, t) in enumerate([(ps, '(A) Explanation space (PCA of Shapley vectors)'), (pf, '(B) Standardized feature space (PCA)')]):
    for c in range(3): ax[k].scatter(P[lab_tr == c, 0], P[lab_tr == c, 1], s=26, c=C[c], alpha=.8, label=L[c], edgecolor='k', linewidth=.3)
    ax[k].set_title(t, fontsize=10.5); ax[k].set_xlabel('PC1'); ax[k].set_ylabel('PC2'); ax[k].grid(alpha=.25)
lo, hi = np.percentile(pf, [1, 99], axis=0); ax[1].set_xlim(lo[0] - 1, hi[0] + 1); ax[1].set_ylim(lo[1] - 1, hi[1] + 1)
nout = int(((pf[:, 0] > hi[0] + 1) | (pf[:, 1] > hi[1] + 1) | (pf[:, 1] < lo[1] - 1)).sum())
ax[1].text(0.98, 0.03, f'{nout} outliers beyond axis range', transform=ax[1].transAxes, ha='right', fontsize=8, color='0.35')
ax[0].legend(fontsize=8.5, loc='best'); plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig3_embedding.png'), bbox_inches='tight'); plt.close()
# Figure 4: space comparison and external purity
sp = P1['space_comparison_train']; ex = P1['external_raw_criterion']
names = ['Explanation\nspace', 'Feature space\n(standardized)', 'Score\nspace']
ari = [sp['SHAP'][0], sp['feature'][0], sp['score'][0]]; sd = [sp['SHAP'][1], sp['feature'][1], sp['score'][1]]
pur = [ex['purity_SHAP'], ex['purity_feature'], ex['purity_score']]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), dpi=220); cc = ['#C0392B', '#7F8C8D', '#95A5A6']
ax[0].bar(names, ari, yerr=sd, color=cc, capsize=5); ax[0].set_ylabel('Bootstrap ARI (k = 3)'); ax[0].set_title('(A) Cluster stability (training period)')
ax[0].set_ylim(0, 1.08); ax[0].grid(alpha=.3, axis='y')
ax[1].bar(names, pur, color=cc); ax[1].set_ylabel('Purity of raw-camouflaged excursions')
ax[1].set_title(f'(B) Isolation of the externally defined camouflaged set (n={ex["n_raw_camouflaged"]})'); ax[1].set_ylim(0, 1.08); ax[1].grid(alpha=.3, axis='y')
for i, v in enumerate(pur): ax[1].text(i, v + 0.02, f'{v:.2f}', ha='center', fontsize=10, fontweight='bold')
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig4_spaces.png'), bbox_inches='tight'); plt.close()
# Figure 5: held-out coverage with intervals and the separation map
S = pd.read_csv(out('separation_map_test.csv'))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), dpi=220, gridspec_kw={'width_ratios': [1.35, 1]})
designs = ['chart1', 'rule_T2', 'rule_T1', 'rule_T0', 'score3']
labels = ['PARA28 chart\n(1%)', 'Rule r₂\n(Type 2)', 'Rule r₁\n(Type 1)', 'Rule r₀\n(Type 0)', 'Score\n(3%)']
x = np.arange(5); w = .26
for c in range(3):
    vals = [OUT['single_test'][d][f'T{c}'] for d in designs]
    lo_ = [OUT['single_test'][d][f'T{c}'] - OUT['single_test'][d]['ci'][f'T{c}'][0] for d in designs]
    hi_ = [OUT['single_test'][d]['ci'][f'T{c}'][1] - OUT['single_test'][d][f'T{c}'] for d in designs]
    ax[0].bar(x + (c - 1) * w, vals, w, yerr=[lo_, hi_], capsize=3, color=C[c], label=f'Type {c}')
ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=9); ax[0].set_ylabel('Per-type recall (held-out period)'); ax[0].set_ylim(0, 1.12)
ax[0].legend(fontsize=8.5); ax[0].grid(alpha=.3, axis='y'); ax[0].set_title('(A) Coverage of train-calibrated instruments on the held-out period (95% CI)', fontsize=9.5)
r0name = [i for i in S.instrument.unique() if i.startswith('rule_T0')][0]
tvm = S.pivot(index='instrument', columns='type', values='TV').loc[['chart (PARA28)', r0name, 'score']]
sns.heatmap(tvm.values, annot=True, fmt='.2f', cmap='Reds', vmin=0, vmax=1, ax=ax[1], cbar_kws={'label': 'plug-in TV (held-out)'},
            xticklabels=['Type 0', 'Type 1', 'Type 2'], yticklabels=['PARA28 chart', 'Rule r₀', 'Model score'])
ax[1].set_title('(B) Separation map on the held-out period', fontsize=10); plt.tight_layout()
plt.savefig(os.path.join(FIG, 'fig5_coverage_separation.png'), bbox_inches='tight'); plt.close()
# Figure 6: achievable coverage versus alarm budget
Cv = pd.read_csv(out('coverage_vs_budget_test.csv'))
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), dpi=220, sharey=True)
for c in range(3):
    for nm, col, mk in [('chart', '#7F8C8D', 's'), ('score', '#C0392B', 'o')]:
        d = Cv[Cv.instrument == nm]
        ax[c].plot(100 * d.budget_train, d[f'T{c}'], marker=mk, color=col, lw=2, label=('PARA28 chart' if nm == 'chart' else 'Model score'))
    ax[c].set_xscale('log'); ax[c].set_title(f'Type {c}' + (' (electrically silent)' if c == 0 else ''), fontsize=10)
    ax[c].set_xlabel('Alarm budget (% of normal production, train-calibrated)'); ax[c].grid(alpha=.3)
ax[0].set_ylabel('Recall on held-out period'); ax[0].legend(fontsize=8.5); plt.tight_layout()
plt.savefig(os.path.join(FIG, 'fig6_budget_curves.png'), bbox_inches='tight'); plt.close()
print('saved', out('part3.json'), 'and figures in', FIG)

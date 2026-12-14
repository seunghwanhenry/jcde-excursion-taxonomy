#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 3 - raw-unit profiles, neutral-probe sweep on both periods, external criterion on the held-out period,
one-sided separation with intervals, and Figures 2-6. Requires the outputs of steps 1 and 2."""
import os, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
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

# ---- raw profiles (Table 4), training period ----
top = ['PARA28', 'PARA23', 'PARA25', 'PARA20', 'PARA6', 'PARA24']; rows = []
for c in range(3):
    m = lab_tr == c
    rows.append([f'Type {c}', int(m.sum())] + [f'{Xtr[f].values[A_tr][m].mean():.3f} ± {Xtr[f].values[A_tr][m].std():.3f}' for f in top])
rows.append(['Normal', int(N_tr.sum())] + [f'{Xtr[f].values[N_tr].mean():.3f} ± {Xtr[f].values[N_tr].std():.3f}' for f in top])
OUT['raw_profiles_train'] = {'cols': top, 'rows': rows}

# ---- neutral-probe sweep (Table 3): phi <= eps ("at most eps") and |phi| < eps, both periods ----
sweep = {}
for eps in [0.002, 0.005, 0.01, 0.02]:
    for nm, S, L in [('train', SV_tr, lab_tr), ('test', SV_te, lab_te)]:
        for d, mask in [('atmost', S[:, j28] <= eps), ('abs', np.abs(S[:, j28]) < eps)]:
            sweep[f'{nm}_{d}_{eps}'] = {'n': int(mask.sum()), 'N': int(len(mask)), 'frac': float(mask.mean()),
                                        'purity': float(max(Counter(L[mask]).values()) / max(mask.sum(), 1)),
                                        'in_T0': float(np.mean(L[mask] == 0))}
OUT['neutral_sweep'] = sweep
p90 = np.quantile(Xtr['PARA28'].values[N_tr], 0.90); cam_te = Xte['PARA28'].values[A_te] < p90
OUT['external_test'] = {'n_cam': int(cam_te.sum()), 'frac': float(cam_te.mean()), 'n_cam_in_T0': int(np.sum(lab_te[cam_te] == 0)),
                        'share_T0': float(np.mean(lab_te[cam_te] == 0)), 'n_T0': int(np.sum(lab_te == 0)),
                        'T0_frac_cam': float(np.mean(cam_te[lab_te == 0]))}

# ---- one-sided separation KS+ on the held-out period with intervals (Corollary 2) ----
def ksplus(vt, v0):
    c = np.unique(np.concatenate([vt, v0]))
    Ft = 1 - np.searchsorted(np.sort(vt), c, side='left') / len(vt); F0 = 1 - np.searchsorted(np.sort(v0), c, side='left') / len(v0)
    return float(max(0.0, np.max(Ft - F0)))
ks = {}
for nm, v in [('chart', Xte['PARA28'].values), ('score', pred_te)]:
    for t in range(3):
        vt = v[A_te[lab_te == t]]; v0 = v[N_te]; k0 = ksplus(vt, v0)
        bs = [ksplus(vt[rs.choice(len(vt), len(vt))], v0[rs.choice(len(v0), len(v0))]) for _ in range(200)]
        ks[f'{nm}_T{t}'] = [k0, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
OUT['ks_plus_test'] = ks
json.dump(OUT, open(out('part3.json'), 'w'), indent=1, default=float)
print(json.dumps({k: OUT[k] for k in ['external_test', 'ks_plus_test']}, indent=1))

# ================= Figures 2-6 =================
C = ['#C0392B', '#2471A3', '#7F8C8D']; L = ['Type 0 (electrically silent)', 'Type 1', 'Type 2']
# Figure 2: mean explanation profiles (training period)
prof = pd.DataFrame(SV_tr, columns=feat).groupby(lab_tr).mean(); sel = prof.abs().mean().sort_values(ascending=False).head(9).index
plt.figure(figsize=(10, 3.4), dpi=220); sns.heatmap(prof[sel].round(3) + 0.0, cmap='RdBu_r', center=0, annot=True, fmt='.3f', cbar_kws={'label': 'mean Shapley value'})
plt.yticks([0.5, 1.5, 2.5], [f'Type {c} (n={int((lab_tr == c).sum())})' for c in range(3)], rotation=0); plt.xlabel('')
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig2_type_profiles.png'), bbox_inches='tight'); plt.close()
# Figure 3: embeddings (training period)
ps = PCA(2, random_state=RNG).fit_transform(SV_tr); pf = PCA(2, random_state=RNG).fit_transform(StandardScaler().fit(Xtr).transform(Xtr.iloc[A_tr]))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), dpi=220)
for k, (P, t) in enumerate([(ps, '(A) Explanation space (PCA of Shapley vectors)'), (pf, '(B) Standardized feature space (PCA)')]):
    for c in range(3): ax[k].scatter(P[lab_tr == c, 0], P[lab_tr == c, 1], s=26, c=C[c], alpha=.8, label=L[c], edgecolor='k', linewidth=.3)
    ax[k].set_title(t, fontsize=10.5); ax[k].set_xlabel('PC1'); ax[k].set_ylabel('PC2'); ax[k].grid(alpha=.25)
lo, hi = np.percentile(pf, [1, 99], axis=0); ax[1].set_xlim(lo[0] - 1, hi[0] + 1); ax[1].set_ylim(lo[1] - 1, hi[1] + 1)
nout = int(((pf[:, 0] > hi[0] + 1) | (pf[:, 0] < lo[0] - 1) | (pf[:, 1] > hi[1] + 1) | (pf[:, 1] < lo[1] - 1)).sum())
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
# Figure 5: held-out coverage with exact binomial intervals, and the separation map
S = pd.read_csv(out('separation_map_test.csv')); single = P2['single_instruments']
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), dpi=220, gridspec_kw={'width_ratios': [1.35, 1]})
designs = ['chart1', 'rule_T2', 'rule_T1', 'rule_T0', 'score3']
labels = ['PARA28 chart\n(1%)', 'Rule r₂\n(Type 2)', 'Rule r₁\n(Type 1)', 'Rule r₀\n(Type 0)', 'Score\n(3%)']
x = np.arange(5); w = .26
for c in range(3):
    vals = np.array([single[d][f'T{c}'] for d in designs]); cps = np.array([single[d][f'T{c}_cp'] for d in designs])
    ax[0].bar(x + (c - 1) * w, vals, w, yerr=[vals - cps[:, 0], cps[:, 1] - vals], capsize=3, color=C[c], label=f'Type {c}')
ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=9); ax[0].set_ylabel('Per-type recall (held-out period)'); ax[0].set_ylim(0, 1.12)
ax[0].legend(fontsize=8.5); ax[0].grid(alpha=.3, axis='y'); ax[0].set_title('(A) Held-out recall of train-calibrated instruments (exact 95% CI)', fontsize=9.5)
tvm = S.pivot(index='instrument', columns='type', values='TV').loc[['chart', 'rule_T0', 'score']]
sns.heatmap(tvm.values, annot=True, fmt='.2f', cmap='Reds', vmin=0, vmax=1, ax=ax[1], cbar_kws={'label': 'plug-in TV (held-out)'},
            xticklabels=['Type 0', 'Type 1', 'Type 2'], yticklabels=['PARA28 chart', 'Rule r₀', 'Model score'])
ax[1].set_title('(B) Separation map on the held-out period', fontsize=10); plt.tight_layout()
plt.savefig(os.path.join(FIG, 'fig5_coverage_separation.png'), bbox_inches='tight'); plt.close()
# Figure 6: observed coverage versus alarm budget
Cv = pd.read_csv(out('coverage_vs_budget_test.csv'))
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), dpi=220, sharey=True)
for c in range(3):
    for nm, col, mk in [('chart', '#7F8C8D', 's'), ('score', '#C0392B', 'o')]:
        d = Cv[Cv.instrument == nm]
        ax[c].plot(100 * d.budget_train, d[f'T{c}'], marker=mk, color=col, lw=2, label=('PARA28 chart' if nm == 'chart' else 'Model score'))
    ax[c].set_xscale('log'); ax[c].set_title(f'Type {c}' + (' (electrically silent)' if c == 0 else ''), fontsize=10)
    ax[c].set_xticks([0.5, 1, 2, 5, 10, 20]); ax[c].set_xticklabels(['0.5', '1', '2', '5', '10', '20']); ax[c].minorticks_off()
    ax[c].set_xlabel('Nominal training false-alarm rate (%)'); ax[c].grid(alpha=.3)
ax[0].set_ylabel('Recall on held-out period'); ax[0].legend(fontsize=8.5); plt.tight_layout()
plt.savefig(os.path.join(FIG, 'fig6_budget_curves.png'), bbox_inches='tight'); plt.close()
print('saved', out('part3.json'), 'and figures in', FIG)

# Shapley-space excursion taxonomy and coverage bounds for etch monitoring design

Analysis code for:

> Song, S. From explanation to design: Shapley-space excursion taxonomy and provable coverage bounds for monitoring-system design in semiconductor etching. *Journal of Computational Design and Engineering* (under review, manuscript JCDE-2026-601).

The scripts reproduce every number, table and figure of the paper from the production records. **The records themselves are confidential and are not part of this repository** (see Data availability in the paper).

## Requirements

Python 3 (tested with 3.13) and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The reported results were produced with the versions pinned there. Other versions of LightGBM or SHAP can change the fitted trees slightly and therefore the last digits of some results.

## Data

Place the records at `data/PROJECT1.csv`, or point the scripts to another location with the `JCDE_DATA` environment variable. The file has one row per run in chronological order, the process variables `PARA3` to `PARA38` scaled to [0, 1], and the quality index `PARA39`. `PARA16` is constant and is dropped, leaving 35 features.

## Running

Run the four steps in order from the repository root. Each step reads what the previous one saved in `results/` (change with `JCDE_RESULTS`).

```bash
python src/01_explain_and_cluster.py
python src/02_instruments_and_design.py
python src/03_uncertainty_and_figures.py
python src/04_rule_search_sensitivity.py
```

A full run takes a few minutes on an ordinary laptop.

| Script | What it computes | Paper |
|---|---|---|
| `01_explain_and_cluster.py` | Chronological split; detector; cross-fitted Shapley vectors on the training period; cluster-count selection; taxonomy and assignment of the held-out period; PERMANOVA; external raw-camouflage criterion; space comparison; estimator, detector and algorithm checks | Tables 1 to 3; Sections 5.1 to 5.3 |
| `02_instruments_and_design.py` | Chart, rule search and model-score channel calibrated on the training period; per-type coverage on the held-out period; separation map; budget curves; enumeration of unions with the matched-budget score channel | Tables 5 to 8; Algorithm 2 |
| `03_uncertainty_and_figures.py` | Severity test; raw-variable profiles; neutral-probe sweep; one-sided separation with intervals; bootstrap intervals; paired matched-budget differences; Figures 2 to 6 | Tables 3 to 7; Figures 2 to 6 |
| `04_rule_search_sensitivity.py` | Re-derivation of the rules under nine combinations of alarm cap and precision floor, and comparison of every union with the matched-budget score channel | Section 5.7 |

## Settings

All fixed settings are in `src/common.py` and listed in Table 8 of the paper: control limit 0.38 on `PARA39`, first 70% of records for training, LightGBM regressor (400 trees, learning rate 0.05, 31 leaves, minimum child size 20, row and column subsampling 0.8, L2 penalty 1.0, seed 42).

Missing values (211 cells) are filled with column medians of the whole record, as in the paper. Setting `JCDE_IMPUTE=train` fills them with training-period medians instead and reproduces the imputation check stated in Section 4 of the paper.

## Contact

Seunghwan Song, Korea National University of Transportation (seunghwan@ut.ac.kr)

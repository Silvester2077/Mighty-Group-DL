"""Validation-only check of the boosting baseline from notebook 03 (Task 3).

Question: why does the boosting model fitted on the full training set reach a lower
validation PR-AUC (0.9971) than the same settings fitted on the 200,000-row search subset
(0.9999)?

The script loads the model saved by notebook 03 and scores the validation split after every
boosting iteration. It does not refit anything and it never reads the test split.

Run after notebook 03:
    python scripts/check_boosting_iterations.py

Outputs:
    artifacts/boosting_staged_val_ap.csv
    artifacts/figures/boosting_staged_val_ap.png
"""
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dlc_data import ARTIFACTS, CACHE

# Validation arrays written by notebook 02. The test arrays are not opened.
X_val = np.load(CACHE / "X_val.npy")
y_val = np.load(CACHE / "y_val.npy")
tree = joblib.load(CACHE / "models" / "tree.joblib")

rows = []
for iteration, raw in enumerate(tree.staged_decision_function(X_val), start=1):
    raw = np.asarray(raw).ravel()
    top100 = np.argsort(-raw, kind="stable")[:100]
    rows.append(dict(iteration=iteration,
                     val_pr_auc=average_precision_score(y_val, raw),
                     raw_score_min=float(raw.min()),
                     raw_score_max=float(raw.max()),
                     benign_in_top100=int((y_val[top100] == 0).sum())))

table = pd.DataFrame(rows)
table.to_csv(ARTIFACTS / "boosting_staged_val_ap.csv", index=False)

best = table.loc[table.val_pr_auc.idxmax()]
last = table.iloc[-1]
print(f"Validation flows: {len(y_val):,} | boosting iterations in the saved model: {len(table)}")
print(table[table.iteration.isin([1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])].round(6).to_string(index=False))
print(f"Best iteration: {int(best.iteration)} with validation PR-AUC {best.val_pr_auc:.8f}")
print(f"Last iteration: {int(last.iteration)} with validation PR-AUC {last.val_pr_auc:.8f}")
print(f"Raw score range at the best iteration: {best.raw_score_min:.2f} .. {best.raw_score_max:.2f}")
print(f"Raw score range at the last iteration: {last.raw_score_min:.2f} .. {last.raw_score_max:.2f}")
print(f"Benign flows among the 100 highest scores: best iteration {int(best.benign_in_top100)}, "
      f"last iteration {int(last.benign_in_top100)}")

fig, ax = plt.subplots(figsize=(3.5, 2.5), layout="constrained")
ax.plot(table.iteration, table.val_pr_auc, color="#20559B", lw=1.4)
ax.axvline(best.iteration, ls="--", lw=1.0, color="#68768B")
ax.annotate(f"best: iteration {int(best.iteration)}", xy=(best.iteration, table.val_pr_auc.min()),
            xytext=(4, 4), textcoords="offset points", fontsize=7, color="#68768B")
ax.set(xlabel="Boosting iteration (number of trees)",
       ylabel="Validation PR-AUC (unitless)")
ax.tick_params(labelsize=7)
ax.xaxis.label.set_size(8)
ax.yaxis.label.set_size(8)
ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(ARTIFACTS / "figures" / "boosting_staged_val_ap.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved artifacts/boosting_staged_val_ap.csv and artifacts/figures/boosting_staged_val_ap.png")

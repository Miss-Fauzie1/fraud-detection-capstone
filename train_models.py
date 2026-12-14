"""
Chapter 4 - Model Training and Evaluation
Anomaly Detection in Mobile Money Transactions Using Bayesian Networks
and Isolation Forest (PaySim)

Run:   python train_models.py
In VS Code, each "# %%" block also runs as a notebook-style cell.

Setup (once):
    pip install pandas numpy scikit-learn pgmpy matplotlib joblib
Put the PaySim csv at:  data/paysim.csv
"""

# %% 1. Imports and settings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import KBinsDiscretizer

try:  # pgmpy >= 1.0
    from pgmpy.models import DiscreteBayesianNetwork as BayesNet
except ImportError:  # older pgmpy
    from pgmpy.models import BayesianNetwork as BayesNet
from pgmpy.estimators import HillClimbSearch

try:  # pgmpy >= 1.1
    from pgmpy.parameter_estimator import DiscreteBayesianEstimator

    def make_estimator():
        return DiscreteBayesianEstimator(prior_type="BDeu", equivalent_sample_size=10)

except ImportError:  # older pgmpy
    from pgmpy.estimators import BayesianEstimator

    def make_estimator():
        return BayesianEstimator  # fit() args passed separately below

from pgmpy.inference import VariableElimination

SEED = 42
DATA_PATH = Path("data/paysim.csv")
OUT = Path("results")
OUT.mkdir(exist_ok=True)

# %% 2. Load data
cols = [
    "step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest", "isFraud",
]
df = pd.read_csv(DATA_PATH, usecols=cols)
print("Raw shape:", df.shape, "| fraud rate:", round(df.isFraud.mean() * 100, 3), "%")

# Fraud in PaySim only occurs in TRANSFER and CASH_OUT, so we model those two types
df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].reset_index(drop=True)
print("After type filter:", df.shape, "| frauds:", int(df.isFraud.sum()))

# %% 3. Feature engineering
df["errorBalanceOrig"] = df.newbalanceOrig + df.amount - df.oldbalanceOrg
df["errorBalanceDest"] = df.oldbalanceDest + df.amount - df.newbalanceDest
df["hour"] = df.step % 24
df["isCashOut"] = (df["type"] == "CASH_OUT").astype(int)
df["logAmount"] = np.log1p(df.amount)

FEATURES = [
    "logAmount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
    "newbalanceDest", "errorBalanceOrig", "errorBalanceDest", "hour", "isCashOut",
]
X, y = df[FEATURES], df["isFraud"]

# %% 4. Split: 70% train / 30% test (stratified), then 80/20 train/validation
#       Validation is used only to choose each model's decision threshold.
X_trf, X_test, y_trf, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED
)
X_train, X_val, y_train, y_val = train_test_split(
    X_trf, y_trf, test_size=0.20, stratify=y_trf, random_state=SEED
)
fraud_rate = float(y_train.mean())
print(f"Train {len(X_train):,} | Val {len(X_val):,} | Test {len(X_test):,} | fraud rate {fraud_rate:.4%}")


# %% 5. Evaluation helpers
def best_f1_threshold(y_true, scores):
    p, r, t = precision_recall_curve(y_true, scores)
    f1 = 2 * p * r / (p + r + 1e-12)
    return t[np.argmax(f1[:-1])]


def evaluate(name, y_true, scores, threshold):
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "model": name,
        "ROC_AUC": roc_auc_score(y_true, scores),
        "PR_AUC": average_precision_score(y_true, scores),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


# %% 6. Model 1: Isolation Forest (unsupervised - labels are NOT used to fit)
iso = IsolationForest(
    n_estimators=200,
    max_samples=1024,
    contamination=fraud_rate,
    n_jobs=-1,
    random_state=SEED,
)
iso.fit(X_train)

# Higher score = more anomalous
iso_val = -iso.score_samples(X_val)
iso_test = -iso.score_samples(X_test)
iso_thr = best_f1_threshold(y_val, iso_val)
iso_res = evaluate("Isolation Forest", y_test, iso_test, iso_thr)
print(iso_res)
joblib.dump(iso, OUT / "isolation_forest.joblib")

# %% 7. Model 2: Bayesian Network
# 7a. Discretise (Bayesian Networks here use discrete variables)
BN_FEATS = ["isCashOut", "logAmount", "oldbalanceOrg", "errorBalanceOrig",
            "errorBalanceDest", "hour_block"]
CONT = ["logAmount", "oldbalanceOrg", "errorBalanceOrig", "errorBalanceDest"]

disc = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile")
disc.fit(X_train[CONT])


def to_discrete(Xd):
    out = pd.DataFrame(index=Xd.index)
    out["isCashOut"] = Xd["isCashOut"].astype(int)
    out[CONT] = disc.transform(Xd[CONT]).astype(int)
    out["hour_block"] = (Xd["hour"] // 6).astype(int)  # 4 time blocks
    return out[BN_FEATS]


# 7b. Training sample: all fraud + a sample of legitimate rows (keeps structure
#     learning fast). Prior is corrected back to the true fraud rate afterwards.
fraud_idx = y_train[y_train == 1].index
legit_idx = y_train[y_train == 0].sample(200_000, random_state=SEED).index
bn_idx = fraud_idx.union(legit_idx)
bn_train = to_discrete(X_train.loc[bn_idx])
bn_train["isFraud"] = y_train.loc[bn_idx].astype(int)
sample_rate = bn_train["isFraud"].mean()
bn_train = bn_train.astype("category")  # pgmpy >= 1.1 treats int columns as continuous

# 7c. Network structure. The Hill Climb search is NOT perfectly repeatable in pgmpy
#     (repeated runs gave slightly different graphs, PR-AUC 0.446 to 0.478), so the
#     structure used for the thesis results is frozen below. Set RELEARN_STRUCTURE = True
#     to run the search again and print the edges it finds.
RELEARN_STRUCTURE = False
THESIS_EDGES = [
    ("errorBalanceOrig", "isCashOut"), ("errorBalanceOrig", "isFraud"),
    ("errorBalanceOrig", "logAmount"), ("errorBalanceOrig", "oldbalanceOrg"),
    ("isCashOut", "errorBalanceDest"), ("isCashOut", "hour_block"),
    ("isFraud", "errorBalanceDest"), ("isFraud", "hour_block"), ("isFraud", "isCashOut"),
    ("logAmount", "hour_block"), ("logAmount", "isCashOut"), ("logAmount", "isFraud"),
    ("oldbalanceOrg", "errorBalanceDest"), ("oldbalanceOrg", "logAmount"),
]
if RELEARN_STRUCTURE:
    edges = list(HillClimbSearch(bn_train).estimate(
        scoring_method="bic-d", max_indegree=3, show_progress=False).edges())
else:
    edges = THESIS_EDGES
bn = BayesNet(edges)
bn.add_nodes_from(bn_train.columns)
est = make_estimator()
if isinstance(est, type):  # older pgmpy API
    bn.fit(bn_train, estimator=est, prior_type="BDeu", equivalent_sample_size=10)
else:
    bn.fit(bn_train, estimator=est)
print("Learned edges:", sorted(bn.edges()))
joblib.dump(bn, OUT / "bayesian_network.joblib")

# 7d. Inference. Discretised rows repeat a lot, so query each unique pattern once.
infer = VariableElimination(bn)


def prior_correct(p):
    odds = p / (1 - p + 1e-12)
    shift = (fraud_rate / (1 - fraud_rate)) / (sample_rate / (1 - sample_rate))
    o = odds * shift
    return o / (1 + o)


def bn_scores(Xd):
    d = to_discrete(Xd)
    uniq = d.drop_duplicates().copy()
    probs = []
    for row in uniq.itertuples(index=False):
        try:
            q = infer.query(["isFraud"], evidence=dict(zip(BN_FEATS, map(int, row))),
                            show_progress=False)
            probs.append(float(q.values[1]))
        except Exception:  # unseen state -> fall back to training prior
            probs.append(float(sample_rate))
    uniq["p"] = probs
    p = d.merge(uniq, on=BN_FEATS, how="left")["p"].to_numpy()
    return prior_correct(p)


bn_val = bn_scores(X_val)
bn_test = bn_scores(X_test)
bn_thr = best_f1_threshold(y_val, bn_val)
bn_res = evaluate("Bayesian Network", y_test, bn_test, bn_thr)
print(bn_res)

# Everything the web app needs to score new transactions
joblib.dump(
    {
        "iso": iso, "iso_threshold": float(iso_thr),
        "bn": bn, "bn_threshold": float(bn_thr),
        "disc": disc, "fraud_rate": fraud_rate, "sample_rate": float(sample_rate),
        "features": FEATURES, "cont": CONT, "bn_feats": BN_FEATS,
    },
    OUT / "scoring_bundle.joblib",
)

# %% 8. Results table and curves (for Chapter 4 tables/figures)
results = pd.DataFrame([iso_res, bn_res]).round(4)
results.to_csv(OUT / "metrics.csv", index=False)
print(results.to_string(index=False))

plt.figure(figsize=(6, 4.5))
for name, s in [("Isolation Forest", iso_test), ("Bayesian Network", bn_test)]:
    p, r, _ = precision_recall_curve(y_test, s)
    plt.plot(r, p, label=f"{name} (AP={average_precision_score(y_test, s):.3f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves (Test Set)")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "pr_curves.png", dpi=300)
plt.show()

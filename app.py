"""
Mobile Money Fraud Scorer - web interface for the Chapter 4 models.

Run (from the project folder, with the venv active):
    pip install streamlit
    streamlit run app.py

Requires results/scoring_bundle.joblib, which is created by train_models.py.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pgmpy.inference import VariableElimination

BUNDLE_PATH = Path("results/scoring_bundle.joblib")
SUPPORTED_TYPES = ["TRANSFER", "CASH_OUT"]
REQUIRED = ["type", "amount", "oldbalanceOrg", "newbalanceOrig",
            "oldbalanceDest", "newbalanceDest"]

st.set_page_config(page_title="Mobile Money Fraud Scorer", page_icon="🛡️", layout="wide")


# --------------------------------------------------------------------------
# Model loading and scoring
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained models...")
def load_bundle():
    b = joblib.load(BUNDLE_PATH)
    b["infer"] = VariableElimination(b["bn"])
    return b


if not BUNDLE_PATH.exists():
    st.error(
        "Could not find results/scoring_bundle.joblib. "
        "Run `python train_models.py` first, then restart this app."
    )
    st.stop()

B = load_bundle()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["logAmount"] = np.log1p(df["amount"])
    out["oldbalanceOrg"] = df["oldbalanceOrg"]
    out["newbalanceOrig"] = df["newbalanceOrig"]
    out["oldbalanceDest"] = df["oldbalanceDest"]
    out["newbalanceDest"] = df["newbalanceDest"]
    out["errorBalanceOrig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    out["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    out["hour"] = df["hour"]
    out["isCashOut"] = (df["type"] == "CASH_OUT").astype(int)
    return out[B["features"]]


def to_discrete(X: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=X.index)
    out["isCashOut"] = X["isCashOut"].astype(int)
    out[B["cont"]] = B["disc"].transform(X[B["cont"]]).astype(int)
    out["hour_block"] = (X["hour"] // 6).astype(int)
    return out[B["bn_feats"]]


def prior_correct(p):
    fr, sr = B["fraud_rate"], B["sample_rate"]
    odds = p / (1 - p + 1e-12)
    o = odds * (fr / (1 - fr)) / (sr / (1 - sr))
    return o / (1 + o)


def bn_probability(X: pd.DataFrame) -> np.ndarray:
    d = to_discrete(X)
    uniq = d.drop_duplicates().copy()
    probs = []
    for row in uniq.itertuples(index=False):
        try:
            q = B["infer"].query(["isFraud"], evidence=dict(zip(B["bn_feats"], map(int, row))),
                                 show_progress=False)
            probs.append(float(q.values[1]))
        except Exception:
            probs.append(B["sample_rate"])
    uniq["p"] = probs
    p = d.merge(uniq, on=B["bn_feats"], how="left")["p"].to_numpy()
    return prior_correct(p)


def score(df: pd.DataFrame) -> pd.DataFrame:
    """df needs: type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest,
    newbalanceDest, hour. Returns scores and flags for each row."""
    X = build_features(df)
    res = pd.DataFrame(index=df.index)
    res["errorBalanceOrig"] = X["errorBalanceOrig"]
    res["errorBalanceDest"] = X["errorBalanceDest"]
    res["bn_fraud_probability"] = bn_probability(X)
    res["bn_flag"] = res["bn_fraud_probability"] >= B["bn_threshold"]
    res["iso_anomaly_score"] = -B["iso"].score_samples(X)
    res["iso_flag"] = res["iso_anomaly_score"] >= B["iso_threshold"]
    return res


# --------------------------------------------------------------------------
# Presets for the single-transaction form
# --------------------------------------------------------------------------
PRESETS = {
    "Large account drain": dict(
        type="TRANSFER", amount=1861008.32, oldbalanceOrg=1861008.32, newbalanceOrig=0.0,
        oldbalanceDest=0.0, newbalanceDest=0.0, hour=19),
    "Smaller account drain": dict(
        type="TRANSFER", amount=262434.54, oldbalanceOrg=262434.54, newbalanceOrig=0.0,
        oldbalanceDest=0.0, newbalanceDest=0.0, hour=7),
    "Ordinary cash-out": dict(
        type="CASH_OUT", amount=38110.41, oldbalanceOrg=156371.00, newbalanceOrig=118260.59,
        oldbalanceDest=151874.97, newbalanceDest=189985.38, hour=11),
}

for k, v in PRESETS["Ordinary cash-out"].items():
    st.session_state.setdefault(k, v)


def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[k] = v


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.title("🛡️ Mobile Money Fraud Scorer")
st.caption(
    "Scores transactions with the two models from the study: a Bayesian Network and an "
    "Isolation Forest, both trained on PaySim TRANSFER and CASH_OUT transactions."
)

tab_single, tab_batch, tab_about = st.tabs(["Single transaction", "Batch (CSV)", "About"])

# ---- Single transaction ---------------------------------------------------
with tab_single:
    st.write("Try an example, or enter your own transaction:")
    c1, c2, c3, _ = st.columns([1, 1, 1, 2])
    c1.button("Example: large account drain", on_click=apply_preset, args=("Large account drain",))
    c2.button("Example: smaller account drain", on_click=apply_preset, args=("Smaller account drain",))
    c3.button("Example: ordinary cash-out", on_click=apply_preset, args=("Ordinary cash-out",))
    st.caption("The examples are real rows from PaySim. A drain empties the sender's account "
               "to a recipient whose balance does not change.")

    left, right = st.columns(2)
    with left:
        st.selectbox("Transaction type", SUPPORTED_TYPES, key="type")
        st.number_input("Amount", min_value=0.0, step=100.0, key="amount")
        st.slider("Hour of day (0-23)", 0, 23, key="hour")
    with right:
        st.number_input("Sender balance before", min_value=0.0, step=100.0, key="oldbalanceOrg")
        st.number_input("Sender balance after", min_value=0.0, step=100.0, key="newbalanceOrig")
        st.number_input("Recipient balance before", min_value=0.0, step=100.0, key="oldbalanceDest")
        st.number_input("Recipient balance after", min_value=0.0, step=100.0, key="newbalanceDest")

    row = pd.DataFrame([{k: st.session_state[k] for k in
                         REQUIRED + ["hour"]}])
    r = score(row).iloc[0]

    st.divider()
    a, b = st.columns(2)
    with a:
        st.subheader("Bayesian Network")
        st.metric("Estimated fraud probability", f"{r.bn_fraud_probability:.1%}")
        if r.bn_flag:
            st.error("FLAGGED as likely fraud")
        else:
            st.success("Not flagged")
        st.caption(f"Flag threshold: {B['bn_threshold']:.1%} (chosen to maximise F1 on validation data)")
    with b:
        st.subheader("Isolation Forest")
        st.metric("Anomaly score", f"{r.iso_anomaly_score:.3f}")
        if r.iso_flag:
            st.error("FLAGGED as anomalous")
        else:
            st.success("Not flagged")
        st.caption(f"Flag threshold: {B['iso_threshold']:.3f} (higher score = more unusual)")

    st.info(
        f"Balance checks: sender error = {r.errorBalanceOrig:,.2f}, "
        f"recipient error = {r.errorBalanceDest:,.2f}. "
        "Both are zero when the balances reconcile with the amount."
    )

# ---- Batch ---------------------------------------------------------------
with tab_batch:
    st.write(
        "Upload a CSV with these columns: **type, amount, oldbalanceOrg, newbalanceOrig, "
        "oldbalanceDest, newbalanceDest** and either **step** or **hour**. "
        "The original PaySim file works as-is. Only TRANSFER and CASH_OUT rows are scored."
    )
    template = pd.DataFrame([
        dict(step=1, type="TRANSFER", amount=181.0, oldbalanceOrg=181.0, newbalanceOrig=0.0,
             oldbalanceDest=0.0, newbalanceDest=0.0),
        dict(step=14, type="CASH_OUT", amount=1500.0, oldbalanceOrg=20000.0,
             newbalanceOrig=18500.0, oldbalanceDest=50000.0, newbalanceDest=51500.0),
    ])
    st.download_button("Download CSV template", template.to_csv(index=False),
                       "template.csv", "text/csv")

    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        if "hour" not in data.columns and "step" in data.columns:
            data["hour"] = data["step"] % 24
        missing = [c for c in REQUIRED + ["hour"] if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            data["type"] = data["type"].astype(str).str.upper()
            ok = data["type"].isin(SUPPORTED_TYPES)
            if (~ok).any():
                st.warning(f"{(~ok).sum():,} rows are not TRANSFER or CASH_OUT and were not scored.")
            with st.spinner(f"Scoring {ok.sum():,} transactions..."):
                scored = score(data[ok])
            out = data.join(scored)
            out["verdict"] = np.where(
                ~ok, "Not scored",
                np.where(out["bn_flag"] & out["iso_flag"], "Flagged by both",
                         np.where(out["bn_flag"], "Flagged by Bayesian Network",
                                  np.where(out["iso_flag"], "Flagged by Isolation Forest", "Not flagged"))))

            m1, m2, m3 = st.columns(3)
            m1.metric("Transactions scored", f"{ok.sum():,}")
            m2.metric("Flagged by Bayesian Network", f"{int(out['bn_flag'].fillna(False).sum()):,}")
            m3.metric("Flagged by Isolation Forest", f"{int(out['iso_flag'].fillna(False).sum()):,}")

            if "isFraud" in out.columns:
                actual = int(out.loc[ok, "isFraud"].sum())
                caught_bn = int((out["bn_flag"].fillna(False) & (out["isFraud"] == 1)).sum())
                caught_iso = int((out["iso_flag"].fillna(False) & (out["isFraud"] == 1)).sum())
                st.info(f"The file contains {actual:,} labelled frauds. Bayesian Network caught "
                        f"{caught_bn:,}; Isolation Forest caught {caught_iso:,}.")

            show = out.sort_values("bn_fraud_probability", ascending=False)
            st.dataframe(show.head(1000), use_container_width=True)
            st.download_button("Download all scored rows", out.to_csv(index=False),
                               "scored_transactions.csv", "text/csv")

# ---- About ---------------------------------------------------------------
with tab_about:
    st.markdown(
        """
**What this is.** A research prototype that accompanies the thesis *Anomaly Detection in Mobile
Money Transactions Using Bayesian Networks and Isolation Forest*. It applies the trained models
from Chapter 4 to new transactions.

**Models.** The *Bayesian Network* learns from labelled data how transaction features relate to
fraud and returns a fraud probability. The *Isolation Forest* is unsupervised and returns an
anomaly score. Each has a decision threshold chosen on validation data.

**Limits.** The models were trained on PaySim, a synthetic dataset, and only on TRANSFER and
CASH_OUT transactions. Outputs are estimates for research and demonstration, not for making
real decisions about customers' accounts.
"""
    )

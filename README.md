# Fraud Detection Capstone

**Anomaly Detection in Mobile Money Transactions Using Bayesian Networks and Isolation Forest: A Comparative Machine Learning Study in the Ghanaian Mobile Money Context**

An end-to-end data science project that compares an unsupervised **Isolation Forest** with a **Bayesian Network** for detecting fraud in mobile money transactions, using the [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) dataset. It includes the training and evaluation pipeline and a small web app for scoring new transactions.

## Results

Test set: 831,123 transactions (2,464 fraudulent). PaySim fraud occurs only in TRANSFER and CASH_OUT transactions, so the analysis uses those two types.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Isolation Forest | 0.900 | 0.041 | 0.074 | 0.198 | 0.108 |
| Bayesian Network | 0.984 | 0.478 | 0.488 | 0.517 | 0.502 |

The Bayesian Network detects about half of the fraud with roughly 78% fewer false alarms than the Isolation Forest. Because fraud is so rare (0.3% of the filtered data), PR-AUC, precision, recall and F1 are reported instead of accuracy.

## Method in brief

- **Features:** log amount, sender and recipient balances, two balance-reconciliation errors, hour of day and transaction type.
- **Split:** stratified 70/30 train/test, with 20% of the training portion used as a validation set to choose decision thresholds.
- **Isolation Forest:** 200 trees, fitted without labels.
- **Bayesian Network:** variables discretised into quantile bins; structure learned with Hill Climb search and the BIC score, then frozen in the script for reproducibility; parameters estimated with a BDeu prior; inference by variable elimination.

## Project structure

```
fraud-detection-capstone/
├── train_models.py     # data prep, training, evaluation, saves results/
├── app.py              # Streamlit web app for scoring transactions
├── requirements.txt
├── data/               # put paysim.csv here (not included in the repo)
└── results/            # metrics, plots and saved models (created by train_models.py)
```

## How to run

1. Install Python 3.12 and create a virtual environment:
   ```
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # macOS / Linux
   pip install -r requirements.txt
   ```
2. Download PaySim from Kaggle and save it as `data/paysim.csv`.
3. Train and evaluate both models (takes a few minutes):
   ```
   python train_models.py
   ```
4. Launch the web app:
   ```
   streamlit run app.py
   ```

## Limitations

PaySim is synthetic, so results on real mobile money data may differ. The Bayesian Network's structure search is not perfectly repeatable (PR-AUC varied between about 0.446 and 0.478 across repeated runs), which is why the structure is fixed in `train_models.py`. The Isolation Forest is unsupervised while the Bayesian Network uses labels, so the comparison is not strictly like-for-like.

## Author

Fauzia, [github.com/Miss-Fauzie1](https://github.com/Miss-Fauzie1)

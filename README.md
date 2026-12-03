# AI/ML Transaction Fraud Detection

## Run on Windows
1. Install Python 3.10 or 3.11.
2. Extract this folder and open Command Prompt inside it.
3. Run `python -m venv .venv`
4. Run `.venv\\Scripts\\activate`
5. Run `pip install -r requirements.txt`
6. Run `streamlit run app.py`

## Included
- XGBoost fraud classifier
- SMOTE (training split only)
- Isolation Forest anomaly detection
- Accuracy, precision, recall, F1 and confusion matrix
- Optional SHAP global explanation
- CSV upload and transaction prediction form
- Synthetic sample dataset

## Dataset rules
Choose a binary target column: 0 = genuine, 1 = fraud. Other columns become features.
Remove names, phone numbers, card numbers, UPI IDs, passwords, OTPs and direct identifiers.
Do not use features that reveal the outcome after investigation.

## Important limitations
The included dataset is synthetic and is only for demonstrating the software. It does not establish real-world accuracy. The app does not connect to financial networks and cannot guarantee detection of every fraud type. Use authorized representative data, independent validation, calibrated thresholds, privacy/security controls and human review before any real deployment.

GRU sequence modelling is not included in this runnable first version. It requires ordered transaction histories with pseudonymous account IDs and timestamps; random CSV rows are not valid sequences. Add and evaluate it as a separate extension rather than claiming it is already implemented.

# Telecom Customer Churn Prediction

An end-to-end machine learning pipeline and interactive **Streamlit** dashboard for predicting telecom customer churn risk and recommending retention interventions.

## Dataset

- `churn-bigml-80.csv` (2,666 rows, training split)
- `churn-bigml-20.csv` (667 rows, test split)
- Total: **3,333 customer records** across 20 columns (19 account, usage, charge, and customer-service features + `Churn` target).

## Project Files

- `train_model.py` — Loads the train/test splits, encodes categorical features (`State`, `International plan`, `Voice mail plan`), scales numerical features with `StandardScaler`, benchmarks `LogisticRegression`, `RandomForestClassifier`, `AdaBoostClassifier`, and `XGBClassifier` on Accuracy, Precision, Recall, F1-Score, and ROC-AUC, and saves the best model along with preprocessing artifacts (`churn_model.pkl`, `scaler.pkl`, `encoders.pkl`, `feature_columns.pkl`, `model_metrics.json`).
- `app.py` — Streamlit web application (`Telecom Customer Retention & Churn Risk Hub`) for scoring customer profiles in real time across three risk tiers:
  - **Critical Risk ($\ge 70\%$)**
  - **Elevated Risk ($35\%$ to $<70\%$)**
  - **Healthy Profile ($<35\%$)**
- `requirements.txt` — Python dependencies for local execution and cloud deployment.

## Run Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Rebuild the model and generate evaluation metrics:
   ```bash
   python train_model.py
   ```
3. Launch the Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```

## Deploy to Streamlit Community Cloud

1. Push this repository (including `app.py`, `requirements.txt`, and the generated `.pkl` / `.json` artifacts) to GitHub.
2. Go to Streamlit Community Cloud, connect your GitHub repository, set the main file path to `app.py`, and click **Deploy**.

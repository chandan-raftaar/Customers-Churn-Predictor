# Customer Churn Prediction

Predicts which telecom customers are likely to churn using machine learning, with a Streamlit UI and a LangChain-powered chatbot that explains predictions in plain English.

**Live demo** → [Deploy on Streamlit Cloud after cloning]

---

## Problem

A telecom company loses revenue every time a customer cancels. The goal: predict churners *before* they leave, so the retention team can intervene with targeted offers.

- Dataset: 7,043 customers, 43% churn rate (class imbalance challenge)
- Each missed churner costs ~₹5,000 in lost revenue
- Each wasted retention offer costs ~₹200
- **Business goal: maximize recall on churners while keeping precision acceptable**

---

## Approach

### EDA insights
- Customers in the first 12 months churn at **66%** — onboarding is critical
- Month-to-month contracts churn at **51%** vs 31% for two-year contracts
- Electronic check users churn significantly more than auto-pay users
- Fiber optic users without security services are a high-risk segment

### Feature engineering
| Feature | Reasoning |
|---|---|
| `tenure_bucket` | Churn risk is non-linear with tenure — bucketing captures early-month spike |
| `revenue_per_tenure` | High spend relative to tenure = valuable + potentially frustrated |
| `service_count` | More services = more switching cost = lower churn |
| `risky_payment` | Electronic check strongly correlated with churn |
| `is_monthly` | Strongest single predictor after tenure |
| `fiber_no_security` | Specific high-risk segment |

### Modelling
- Baseline: Logistic Regression with `class_weight='balanced'`
- Compared: Random Forest, Gradient Boosting
- **Why not accuracy?** With 43% churn rate, a dumb model gets 57% accuracy by always predicting "no churn". AUC-ROC measures ranking quality regardless of threshold.

| Model | AUC-ROC | F1 |
|---|---|---|
| Logistic Regression | **0.777** | **0.680** |
| Random Forest | 0.763 | 0.660 |
| Gradient Boosting | 0.761 | 0.646 |

LR outperformed tree models because key predictors have roughly linear relationships with churn once encoded. On larger real-world data, XGBoost + SHAP would be the go-to.

---

## Features

- **Predict tab** — enter customer details, get churn probability + risk factors + retention recommendations
- **Explore tab** — EDA charts: churn by contract, tenure, internet service, payment method
- **Model tab** — AUC-ROC, F1, feature importance chart, productionization roadmap
- **AI explanation tab** — LangChain + GPT-3.5 chatbot that answers "Why will this customer churn?" in business English

---

## Run locally

```bash
git clone https://github.com/YOUR_USERNAME/churn-prediction
cd churn-prediction

pip install -r requirements.txt

# Train the model (first run only)
python pipeline.py

# Launch the app
streamlit run app.py
```

For the LangChain chatbot, add your OpenAI API key in the UI (Settings tab) or set:
```bash
export OPENAI_API_KEY=sk-...
```

---

## Project structure

```
churn-prediction/
├── pipeline.py          # Full ML pipeline: EDA → features → train → evaluate
├── app.py               # Streamlit app (4 tabs)
├── requirements.txt
├── data/
│   ├── generate_data.py # Synthetic telco dataset generator
│   └── telco_churn.csv  # Generated dataset (7,043 rows)
└── models/
    ├── churn_model.pkl       # Trained sklearn pipeline
    └── feature_importance.pkl
```

---

## What I'd do next in production

1. **XGBoost + SHAP** — better model, per-prediction waterfall explanations
2. **FastAPI endpoint** — real-time scoring for CRM integration
3. **Evidently AI** — feature drift monitoring (alert if MonthlyCharges distribution shifts)
4. **MLflow** — experiment tracking, model registry
5. **Monthly retraining** — Airflow DAG triggered on new customer data
6. **Threshold tuning** — lower decision threshold to 0.35 to prioritize recall (catch more churners)

---

## Tech stack

Python · scikit-learn · pandas · Streamlit · LangChain · OpenAI

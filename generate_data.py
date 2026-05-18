import numpy as np
import pandas as pd

np.random.seed(42)
N = 7043

tenure = np.random.exponential(scale=32, size=N).clip(1, 72).astype(int)
monthly_charges = np.random.normal(65, 30, N).clip(18, 120).round(2)
contract = np.random.choice(["Month-to-month", "One year", "Two year"],
                            p=[0.55, 0.24, 0.21], size=N)
internet_service = np.random.choice(["DSL", "Fiber optic", "No"],
                                    p=[0.34, 0.44, 0.22], size=N)
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
    p=[0.34, 0.23, 0.22, 0.21], size=N)
senior_citizen = np.random.choice([0, 1], p=[0.84, 0.16], size=N)
partner = np.random.choice(["Yes", "No"], p=[0.48, 0.52], size=N)
dependents = np.random.choice(["Yes", "No"], p=[0.30, 0.70], size=N)
tech_support = np.random.choice(["Yes", "No", "No internet service"],
                                p=[0.29, 0.49, 0.22], size=N)
online_security = np.random.choice(["Yes", "No", "No internet service"],
                                   p=[0.28, 0.50, 0.22], size=N)
paperless_billing = np.random.choice(["Yes", "No"], p=[0.59, 0.41], size=N)
multiple_lines = np.random.choice(["Yes", "No", "No phone service"],
                                  p=[0.42, 0.48, 0.10], size=N)
total_charges = (monthly_charges * tenure + np.random.normal(0, 50, N)).clip(0).round(2)

churn_score = (
    -0.05 * tenure
    + 0.008 * monthly_charges
    + 0.7 * (contract == "Month-to-month").astype(float)
    - 0.4 * (contract == "Two year").astype(float)
    + 0.3 * (internet_service == "Fiber optic").astype(float)
    + 0.25 * (payment_method == "Electronic check").astype(float)
    + 0.2 * senior_citizen
    - 0.15 * (partner == "Yes").astype(float)
    - 0.15 * (tech_support == "Yes").astype(float)
    - 0.12 * (online_security == "Yes").astype(float)
    + 0.1 * (paperless_billing == "Yes").astype(float)
    + np.random.normal(0, 0.3, N)
)
churn_prob = 1 / (1 + np.exp(-churn_score))
churn = (np.random.uniform(size=N) < churn_prob).astype(int)

df = pd.DataFrame({
    "customerID": [f"CUST-{i:05d}" for i in range(N)],
    "gender": np.random.choice(["Male", "Female"], size=N),
    "SeniorCitizen": senior_citizen,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "TechSupport": tech_support,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "Contract": contract,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "Churn": churn,
})

df.to_csv("telco_churn.csv", index=False)
print(f"Dataset saved: {len(df)} rows, churn rate = {df['Churn'].mean():.1%}")

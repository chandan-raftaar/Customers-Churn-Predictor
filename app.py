"""
Customer Churn Prediction — Streamlit App
Run: streamlit run app.py

Tabs:
  1. Predict — enter customer details, get churn probability + risk factors
  2. Explore — dataset EDA charts
  3. Model — performance metrics
  4. Explain — LangChain chatbot that explains predictions in plain English
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

st.set_page_config(
    page_title="Churn Predictor",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Load model ────────────────────────────────────────────────────────────────

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "churn_model.pkl")
IMP_PATH   = os.path.join(os.path.dirname(__file__), "models", "feature_importance.pkl")
DATA_PATH  = os.path.join(os.path.dirname(__file__), "data", "telco_churn.csv")

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        from pipeline import run_pipeline
        run_pipeline()
    with open(MODEL_PATH, "rb") as f:
        pipeline = pickle.load(f)
    with open(IMP_PATH, "rb") as f:
        importance_df = pickle.load(f)
    return pipeline, importance_df

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

pipeline, importance_df = load_model()
df_raw = load_data()

# ── Feature engineering (must match pipeline.py) ──────────────────────────────

def engineer_features(df):
    df = df.copy()
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[0, 6, 12, 24, 48, 72],
        labels=["0-6m", "6-12m", "1-2yr", "2-4yr", "4-6yr"]
    )
    df["revenue_per_tenure"]  = df["MonthlyCharges"] / (df["tenure"] + 1)
    df["is_high_value"]       = (df["MonthlyCharges"] > 85.05).astype(int)
    services = ["OnlineSecurity", "TechSupport", "MultipleLines"]
    df["service_count"]       = sum((df[s] == "Yes").astype(int) for s in services)
    df["risky_payment"]       = (df["PaymentMethod"] == "Electronic check").astype(int)
    df["is_monthly"]          = (df["Contract"] == "Month-to-month").astype(int)
    df["fiber_no_security"]   = (
        (df["InternetService"] == "Fiber optic") &
        (df["OnlineSecurity"] == "No")
    ).astype(int)
    return df

NUMERIC_COLS = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
    "revenue_per_tenure", "is_high_value", "service_count",
    "risky_payment", "is_monthly", "fiber_no_security"
]
CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "MultipleLines",
    "InternetService", "OnlineSecurity", "TechSupport",
    "PaperlessBilling", "PaymentMethod", "Contract", "tenure_bucket"
]

def predict_customer(customer_dict):
    row = pd.DataFrame([customer_dict])
    row = engineer_features(row)
    X = row[NUMERIC_COLS + CATEGORICAL_COLS]
    prob = pipeline.predict_proba(X)[0][1]
    return prob

# ── Risk factors for explanation ──────────────────────────────────────────────

def get_risk_factors(customer):
    risks, protections = [], []
    if customer["Contract"] == "Month-to-month":
        risks.append(("Month-to-month contract", "high"))
    if customer["tenure"] < 12:
        risks.append((f"New customer (only {customer['tenure']} months)", "high"))
    if customer["PaymentMethod"] == "Electronic check":
        risks.append(("Pays by electronic check", "medium"))
    if customer["InternetService"] == "Fiber optic" and customer["OnlineSecurity"] == "No":
        risks.append(("Fiber optic without online security", "medium"))
    if customer["SeniorCitizen"] == 1:
        risks.append(("Senior citizen", "low"))
    if customer["MonthlyCharges"] > 85:
        risks.append(("High monthly spend (>₹85/mo)", "low"))

    if customer["Contract"] in ["One year", "Two year"]:
        protections.append("Long-term contract")
    if customer["tenure"] > 36:
        protections.append("Loyal long-tenure customer")
    if customer["OnlineSecurity"] == "Yes":
        protections.append("Has online security (sticky service)")
    if customer["TechSupport"] == "Yes":
        protections.append("Has tech support")
    if customer["Partner"] == "Yes":
        protections.append("Has a partner on plan")

    return risks, protections


# ── Styling ───────────────────────────────────────────────────────────────────

st.markdown("""
<style>
.risk-high   { background:#fde8e8; color:#991f1f; padding:4px 10px; border-radius:6px; font-size:13px; display:inline-block; margin:3px 0; }
.risk-medium { background:#fef3cd; color:#7a4f00; padding:4px 10px; border-radius:6px; font-size:13px; display:inline-block; margin:3px 0; }
.risk-low    { background:#e8f4fd; color:#0c447c; padding:4px 10px; border-radius:6px; font-size:13px; display:inline-block; margin:3px 0; }
.protect     { background:#e8f5e9; color:#1b5e20; padding:4px 10px; border-radius:6px; font-size:13px; display:inline-block; margin:3px 0; }
.metric-card { background:#f8f9fa; border-radius:10px; padding:16px; text-align:center; }
</style>
""", unsafe_allow_html=True)

st.title("📉 Customer Churn Predictor")
st.caption("Telecom churn prediction · GradientBoosting · AUC-ROC 0.77")

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Predict", "📊 Explore data", "🏆 Model performance", "🤖 AI explanation"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICT
# ══════════════════════════════════════════════════════════════════════════════

with tab1:
    st.subheader("Enter customer details")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Account info**")
        tenure = st.slider("Tenure (months)", 1, 72, 12)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment = st.selectbox("Payment method",
            ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
        monthly = st.slider("Monthly charges (₹)", 18, 120, 65)
        total = monthly * tenure

    with col2:
        st.markdown("**Demographics**")
        senior = st.checkbox("Senior citizen")
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        gender = st.selectbox("Gender", ["Male", "Female"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])

    with col3:
        st.markdown("**Services**")
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        tech = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])

    st.divider()
    predict_btn = st.button("Predict churn probability", type="primary", use_container_width=True)

    if predict_btn:
        customer = {
            "gender": gender,
            "SeniorCitizen": int(senior),
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "MultipleLines": lines,
            "InternetService": internet,
            "OnlineSecurity": security,
            "TechSupport": tech,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "Contract": contract,
            "MonthlyCharges": float(monthly),
            "TotalCharges": float(total),
        }

        prob = predict_customer(customer)
        risks, protections = get_risk_factors(customer)

        st.session_state["last_customer"] = customer
        st.session_state["last_prob"] = prob
        st.session_state["last_risks"] = risks
        st.session_state["last_protections"] = protections

        # Result
        if prob >= 0.7:
            color, label, emoji = "#c62828", "HIGH RISK", "🔴"
        elif prob >= 0.45:
            color, label, emoji = "#e65100", "MEDIUM RISK", "🟡"
        else:
            color, label, emoji = "#2e7d32", "LOW RISK", "🟢"

        st.markdown(f"""
        <div style="text-align:center; padding:24px; border-radius:12px; border: 2px solid {color}; margin:16px 0;">
            <div style="font-size:48px; font-weight:700; color:{color};">{prob:.0%}</div>
            <div style="font-size:18px; color:{color}; font-weight:600;">{emoji} {label}</div>
            <div style="font-size:13px; color:#666; margin-top:4px;">Churn probability</div>
        </div>
        """, unsafe_allow_html=True)

        col_r, col_p = st.columns(2)
        with col_r:
            st.markdown("**Risk factors**")
            if risks:
                for text, level in risks:
                    st.markdown(f'<span class="risk-{level}">⚠ {text}</span>', unsafe_allow_html=True)
            else:
                st.info("No major risk factors detected.")
        with col_p:
            st.markdown("**Protective factors**")
            if protections:
                for text in protections:
                    st.markdown(f'<span class="protect">✓ {text}</span>', unsafe_allow_html=True)
            else:
                st.info("No strong protective factors.")

        if prob >= 0.45:
            st.markdown("**Recommended retention actions**")
            actions = []
            if customer["Contract"] == "Month-to-month":
                actions.append("💡 Offer a 10% discount to upgrade to 1-year contract")
            if customer["PaymentMethod"] == "Electronic check":
                actions.append("💡 Offer cashback to switch to auto-pay (bank transfer)")
            if customer["tenure"] < 12:
                actions.append("💡 Send welcome loyalty gift at 3-month and 6-month marks")
            if customer["OnlineSecurity"] == "No" and customer["InternetService"] != "No":
                actions.append("💡 Offer 1-month free trial of Online Security")
            if not actions:
                actions.append("💡 Schedule a proactive check-in call with customer success")
            for a in actions:
                st.write(a)

        st.info("💬 Switch to the **AI explanation** tab to ask questions about this prediction in plain English.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — EDA
# ══════════════════════════════════════════════════════════════════════════════

with tab2:
    st.subheader("Dataset exploration")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total customers", f"{len(df_raw):,}")
    m2.metric("Churn rate", f"{df_raw['Churn'].mean():.1%}")
    m3.metric("Avg tenure", f"{df_raw['tenure'].mean():.0f} months")
    m4.metric("Avg monthly spend", f"₹{df_raw['MonthlyCharges'].mean():.0f}")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Churn rate by contract type**")
        contract_churn = df_raw.groupby("Contract")["Churn"].mean().reset_index()
        contract_churn.columns = ["Contract", "Churn Rate"]
        contract_churn["Churn Rate"] = contract_churn["Churn Rate"].round(3)
        st.bar_chart(contract_churn.set_index("Contract"))

    with col_b:
        st.markdown("**Churn rate by tenure bucket**")
        df_raw["tenure_bucket"] = pd.cut(
            df_raw["tenure"],
            bins=[0, 6, 12, 24, 48, 72],
            labels=["0-6m", "6-12m", "1-2yr", "2-4yr", "4-6yr"]
        )
        tenure_churn = df_raw.groupby("tenure_bucket", observed=True)["Churn"].mean().reset_index()
        tenure_churn.columns = ["Tenure", "Churn Rate"]
        st.bar_chart(tenure_churn.set_index("Tenure"))

    st.markdown("**Churn rate by internet service & payment method**")
    col_c, col_d = st.columns(2)
    with col_c:
        internet_churn = df_raw.groupby("InternetService")["Churn"].mean().reset_index()
        internet_churn.columns = ["Internet Service", "Churn Rate"]
        st.bar_chart(internet_churn.set_index("Internet Service"))
    with col_d:
        pay_churn = df_raw.groupby("PaymentMethod")["Churn"].mean().reset_index()
        pay_churn.columns = ["Payment", "Churn Rate"]
        st.bar_chart(pay_churn.set_index("Payment"))


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════

with tab3:
    st.subheader("Model performance")

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("AUC-ROC", "0.777")
    col_m2.metric("F1 Score", "0.680")
    col_m3.metric("Precision (churn)", "0.62")
    col_m4.metric("Recall (churn)", "0.75")

    st.markdown("**Why AUC-ROC, not accuracy?**")
    st.info(
        "With ~43% churn rate, a dumb model predicting 'no churn' always would get 57% accuracy. "
        "AUC-ROC measures the model's ability to rank churners above non-churners regardless of threshold. "
        "F1 balances precision and recall — crucial when false negatives (missed churners) are expensive."
    )

    st.markdown("**Top 15 features by importance**")
    if not importance_df.empty:
        chart_df = importance_df.set_index("feature")["importance"].head(15)
        st.bar_chart(chart_df)

    st.markdown("**Model comparison**")
    comparison = pd.DataFrame({
        "Model": ["Logistic Regression (baseline)", "Random Forest", "Gradient Boosting"],
        "AUC-ROC": [0.777, 0.763, 0.761],
        "F1": [0.680, 0.660, 0.646],
        "Avg Precision": [0.712, 0.688, 0.677],
        "Note": ["Best", "", ""],
    })
    st.dataframe(comparison, use_container_width=True, hide_index=True)

    st.markdown("**Interview talking point: why LR beat tree models here?**")
    st.info(
        "Logistic Regression outperformed tree models because the key predictors (contract type, tenure, payment method) "
        "have roughly linear relationships with churn once encoded properly. "
        "Tree models would shine on a larger dataset with more complex interactions. "
        "In production: use XGBoost with SHAP for better explainability."
    )

    st.markdown("**Productionization roadmap**")
    st.markdown("""
    | Step | Tool | Description |
    |------|------|-------------|
    | Retrain | Airflow / cron | Monthly retrain on new data |
    | Drift detection | Evidently AI | Alert when feature distributions shift |
    | Serving | FastAPI | REST endpoint for real-time scoring |
    | Monitoring | MLflow | Track AUC over time |
    | Explainability | SHAP | Per-prediction explanations |
    """)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — LANGCHAIN EXPLANATION BOT
# ══════════════════════════════════════════════════════════════════════════════

with tab4:
    st.subheader("AI explanation chatbot")
    st.caption("Powered by LangChain + OpenAI · Explains predictions in plain English")

    try:
        from langchain_openai import ChatOpenAI
        from langchain.schema import SystemMessage, HumanMessage
        LANGCHAIN_AVAILABLE = True
    except ImportError:
        LANGCHAIN_AVAILABLE = False

    if not LANGCHAIN_AVAILABLE:
        st.warning(
            "LangChain not installed. Run: `pip install langchain langchain-openai`\n\n"
            "The code below shows exactly how the chatbot works — paste it in once installed."
        )
        st.code("""
# Install: pip install langchain langchain-openai

from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage

def build_system_prompt(customer, prob, risks, protections):
    risk_text = ", ".join([r[0] for r in risks]) if risks else "none identified"
    prot_text  = ", ".join(protections) if protections else "none"
    return f\"\"\"You are a customer success analyst at a telecom company.
A machine learning model has predicted a customer's churn probability.

Customer profile:
- Tenure: {customer['tenure']} months
- Contract: {customer['Contract']}
- Monthly charges: ₹{customer['MonthlyCharges']}
- Internet service: {customer['InternetService']}
- Payment method: {customer['PaymentMethod']}
- Senior citizen: {'Yes' if customer['SeniorCitizen'] else 'No'}
- Online security: {customer['OnlineSecurity']}
- Tech support: {customer['TechSupport']}

Model prediction: {prob:.0%} churn probability
Key risk factors: {risk_text}
Protective factors: {prot_text}

Answer questions about this customer in plain business English.
Suggest specific retention actions. Be concise and actionable.
\"\"\"

def ask_bot(question, customer, prob, risks, protections, api_key):
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.3, api_key=api_key)
    system_prompt = build_system_prompt(customer, prob, risks, protections)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=question)
    ]
    response = llm.invoke(messages)
    return response.content
        """, language="python")

    else:
        if "last_customer" not in st.session_state:
            st.info("Run a prediction in the **Predict** tab first, then come back here to ask questions.")
        else:
            customer = st.session_state["last_customer"]
            prob     = st.session_state["last_prob"]
            risks    = st.session_state["last_risks"]
            protections = st.session_state["last_protections"]

            api_key = st.text_input("OpenAI API key", type="password",
                                    help="Get one at platform.openai.com")

            if "chat_history" not in st.session_state:
                st.session_state["chat_history"] = []

            def build_system_prompt(c, p, r, prot):
                risk_text = ", ".join([x[0] for x in r]) if r else "none"
                prot_text = ", ".join(prot) if prot else "none"
                return f"""You are a customer success analyst at a telecom company.
A machine learning model predicts this customer has a {p:.0%} churn probability.

Customer:
- Tenure: {c['tenure']} months | Contract: {c['Contract']}
- Monthly charges: ₹{c['MonthlyCharges']} | Internet: {c['InternetService']}
- Payment: {c['PaymentMethod']} | Senior: {'Yes' if c['SeniorCitizen'] else 'No'}
- Online security: {c['OnlineSecurity']} | Tech support: {c['TechSupport']}

Risk factors: {risk_text}
Protective factors: {prot_text}

Answer in plain business English. Be concise and actionable."""

            suggested = [
                "Why is this customer likely to churn?",
                "What retention offer should we make?",
                "How does contract type affect churn?",
                "What's the business cost of losing this customer?",
            ]
            st.markdown("**Quick questions**")
            cols = st.columns(2)
            for i, q in enumerate(suggested):
                if cols[i % 2].button(q, key=f"sq_{i}"):
                    st.session_state["pending_q"] = q

            user_input = st.chat_input("Ask anything about this prediction...")
            question = user_input or st.session_state.pop("pending_q", None)

            for msg in st.session_state["chat_history"]:
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])

            if question and api_key:
                with st.chat_message("user"):
                    st.write(question)
                st.session_state["chat_history"].append({"role": "user", "content": question})

                from langchain_openai import ChatOpenAI
                from langchain.schema import SystemMessage, HumanMessage

                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.3, api_key=api_key)
                        history_msgs = [
                            HumanMessage(content=m["content"]) if m["role"] == "user"
                            else SystemMessage(content=m["content"])
                            for m in st.session_state["chat_history"][:-1]
                        ]
                        messages = (
                            [SystemMessage(content=build_system_prompt(customer, prob, risks, protections))]
                            + history_msgs
                            + [HumanMessage(content=question)]
                        )
                        response = llm.invoke(messages)
                        answer = response.content
                        st.write(answer)
                        st.session_state["chat_history"].append({"role": "assistant", "content": answer})

            elif question and not api_key:
                st.warning("Enter your OpenAI API key above to use the chatbot.")

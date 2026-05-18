"""
Churn Prediction Pipeline
Covers: EDA → Feature Engineering → Modelling → Evaluation → Explainability
Interview-ready: every decision is documented with business reasoning.
"""

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, f1_score, average_precision_score
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_class_weight

import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "telco_churn.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)


# ── 1. LOAD & BASIC EDA ────────────────────────────────────────────────────────

def load_and_eda(path=DATA_PATH):
    df = pd.read_csv(path)
    print("=" * 60)
    print("1. DATA OVERVIEW")
    print("=" * 60)
    print(f"  Shape          : {df.shape}")
    print(f"  Churn rate     : {df['Churn'].mean():.1%}  ← class imbalance present")
    print(f"  Missing values : {df.isnull().sum().sum()}")
    print(f"\n  Numeric summary:")
    print(df[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2).to_string())

    print("\n  Key business insights from EDA:")
    monthly_churn = df.groupby(pd.cut(df["tenure"], bins=[0,12,24,48,72]))["Churn"].mean()
    for bucket, rate in monthly_churn.items():
        print(f"    Tenure {bucket}: churn = {rate:.1%}")

    contract_churn = df.groupby("Contract")["Churn"].mean().sort_values(ascending=False)
    print("\n  Churn by contract type:")
    for c, r in contract_churn.items():
        print(f"    {c:20s}: {r:.1%}")

    return df


# ── 2. FEATURE ENGINEERING ────────────────────────────────────────────────────

def engineer_features(df):
    """
    Interview note: explain *why* each feature is created, not just what it is.
    Business logic drives good features.
    """
    df = df.copy()

    # Tenure segments - churners cluster in early months
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[0, 6, 12, 24, 48, 72],
        labels=["0-6m", "6-12m", "1-2yr", "2-4yr", "4-6yr"]
    )

    # Revenue per month of tenure — proxy for loyalty value
    df["revenue_per_tenure"] = df["MonthlyCharges"] / (df["tenure"] + 1)

    # High spend flag — high-value customers worth special retention effort
    df["is_high_value"] = (df["MonthlyCharges"] > df["MonthlyCharges"].quantile(0.75)).astype(int)

    # Service bundle count — more services = more sticky
    services = ["OnlineSecurity", "TechSupport", "MultipleLines"]
    df["service_count"] = sum(
        (df[s] == "Yes").astype(int) for s in services
    )

    # Risky payment method (electronic check correlates strongly with churn)
    df["risky_payment"] = (df["PaymentMethod"] == "Electronic check").astype(int)

    # Month-to-month flag — biggest single predictor
    df["is_monthly"] = (df["Contract"] == "Month-to-month").astype(int)

    # Fiber optic without security — technically savvy but unprotected → churn risk
    df["fiber_no_security"] = (
        (df["InternetService"] == "Fiber optic") &
        (df["OnlineSecurity"] == "No")
    ).astype(int)

    print("\n" + "=" * 60)
    print("2. FEATURE ENGINEERING — new features created:")
    new_feats = ["tenure_bucket", "revenue_per_tenure", "is_high_value",
                 "service_count", "risky_payment", "is_monthly", "fiber_no_security"]
    for f in new_feats:
        print(f"  + {f}")

    return df


# ── 3. PREPROCESSING ──────────────────────────────────────────────────────────

CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "MultipleLines",
    "InternetService", "OnlineSecurity", "TechSupport",
    "PaperlessBilling", "PaymentMethod", "Contract",
    "tenure_bucket"
]

NUMERIC_COLS = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
    "revenue_per_tenure", "is_high_value", "service_count",
    "risky_payment", "is_monthly", "fiber_no_security"
]


def build_preprocessor():
    return ColumnTransformer(transformers=[
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
    ])


def prepare_data(df):
    df = engineer_features(df)
    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df["Churn"]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# ── 4. MODELLING ──────────────────────────────────────────────────────────────

def train_models(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("3. MODELLING")
    print("=" * 60)
    print("  Strategy: Baseline → Tree ensemble")
    print("  Metric: AUC-ROC + F1 (NOT accuracy — class imbalance!)")
    print("  Class imbalance handling: class_weight='balanced'\n")

    preprocessor = build_preprocessor()

    models = {
        "Logistic Regression (baseline)": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            max_depth=8, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42
        ),
    }

    results = {}
    best_auc = 0
    best_model_name = ""
    best_pipeline = None

    for name, model in models.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, y_prob)
        f1 = f1_score(y_test, y_pred)
        ap = average_precision_score(y_test, y_prob)

        results[name] = {"AUC-ROC": auc, "F1": f1, "Avg Precision": ap, "pipeline": pipe}

        status = "  "
        if auc > best_auc:
            best_auc = auc
            best_model_name = name
            best_pipeline = pipe
            status = "* "

        print(f"  {status}{name}")
        print(f"      AUC-ROC: {auc:.4f}  |  F1: {f1:.4f}  |  Avg Precision: {ap:.4f}")

    print(f"\n  Best model: {best_model_name} (AUC = {best_auc:.4f})")
    return best_pipeline, best_model_name, results


# ── 5. EVALUATION ─────────────────────────────────────────────────────────────

def evaluate(pipeline, X_test, y_test, model_name):
    print("\n" + "=" * 60)
    print("4. DETAILED EVALUATION")
    print("=" * 60)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    print(f"\n  Model: {model_name}")
    print(f"  AUC-ROC  : {roc_auc_score(y_test, y_prob):.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

    cm = confusion_matrix(y_test, y_pred)
    print(f"  Confusion Matrix:")
    print(f"    TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"    FN={cm[1,0]}  TP={cm[1,1]}")

    # Business impact framing — critical for DS interviews
    fp = cm[0, 1]
    fn = cm[1, 0]
    tp = cm[1, 0]
    print(f"\n  Business impact framing:")
    print(f"    False Negatives (missed churners)   : {fn}")
    print(f"    → Each missed churner costs ~₹5,000 in lost revenue")
    print(f"    → Total missed revenue risk = ₹{fn * 5000:,}")
    print(f"    False Positives (wrong retention offer) : {fp}")
    print(f"    → Each wasted offer costs ~₹200")
    print(f"    → Total wasted spend = ₹{fp * 200:,}")
    print(f"    → Net: minimize FN over FP (set threshold lower if needed)")

    return y_prob


# ── 6. FEATURE IMPORTANCE ─────────────────────────────────────────────────────

def get_feature_importance(pipeline, X_train):
    """
    Returns feature importances from the model.
    In your live project, replace this with SHAP for richer explanations.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    # Get feature names after preprocessing
    num_names = NUMERIC_COLS.copy()
    cat_names = list(
        preprocessor.named_transformers_["cat"]
        .get_feature_names_out(CATEGORICAL_COLS)
    )
    all_features = num_names + cat_names

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        return pd.DataFrame()

    importance_df = pd.DataFrame({
        "feature": all_features,
        "importance": importances
    }).sort_values("importance", ascending=False).head(15)

    print("\n" + "=" * 60)
    print("5. TOP FEATURE IMPORTANCES")
    print("=" * 60)
    for _, row in importance_df.iterrows():
        bar = "█" * int(row["importance"] * 100)
        print(f"  {row['feature']:<35s} {bar} {row['importance']:.4f}")

    return importance_df


# ── 7. SAVE MODEL ─────────────────────────────────────────────────────────────

def save_model(pipeline, importance_df):
    model_path = os.path.join(MODEL_DIR, "churn_model.pkl")
    importance_path = os.path.join(MODEL_DIR, "feature_importance.pkl")

    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
    with open(importance_path, "wb") as f:
        pickle.dump(importance_df, f)

    print(f"\n  Model saved → {model_path}")
    print(f"  Importances saved → {importance_path}")


# ── MAIN ──────────────────────────────────────────────────────────────────────

def run_pipeline():
    df = load_and_eda()
    X_train, X_test, y_train, y_test = prepare_data(df)

    best_pipeline, best_name, all_results = train_models(
        X_train, X_test, y_train, y_test
    )
    evaluate(best_pipeline, X_test, y_test, best_name)
    importance_df = get_feature_importance(best_pipeline, X_train)
    save_model(best_pipeline, importance_df)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print("  Next steps:")
    print("  1. Run app.py for the Streamlit UI")
    print("  2. Add SHAP: pip install shap → replace get_feature_importance()")
    print("  3. Add XGBoost: pip install xgboost → add to models dict")
    print("  4. Deploy: streamlit run app.py → share on Streamlit Cloud")

    return best_pipeline, importance_df


if __name__ == "__main__":
    run_pipeline()

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve
)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

DATA_PATH    = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
VISUALS_PATH = "visuals/"
DB_PATH      = "data/churn.db"

os.makedirs(VISUALS_PATH, exist_ok=True)
os.makedirs("data", exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: LOAD DATA
# ─────────────────────────────────────────────

print("Loading data...")
df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")
print(df.head())
print("\nColumns:", df.columns.tolist())
print("\nMissing values:\n", df.isnull().sum())
print("\nData types:\n", df.dtypes)
print("\nChurn distribution:\n", df["Churn"].value_counts())
print(f"\nChurn rate: {(df['Churn'] == 'Yes').mean() * 100:.2f}%")

# ─────────────────────────────────────────────
# STEP 2: CLEAN DATA
# ─────────────────────────────────────────────

print("\nCleaning data...")

# TotalCharges is stored as string — convert to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Fill missing TotalCharges with median
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# Drop duplicates
df = df.drop_duplicates()

# Drop customerID — it's just an identifier, not a feature
df = df.drop(columns=["customerID"])

# Encode Churn: Yes=1, No=0
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Encode binary Yes/No columns
binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling",
               "OnlineSecurity", "OnlineBackup", "DeviceProtection",
               "TechSupport", "StreamingTV", "StreamingMovies"]
for col in binary_cols:
    if col in df.columns:
        df[col] = df[col].map({"Yes": 1, "No": 0, "No internet service": 0, "No phone service": 0})

# Encode gender
df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

# One-hot encode remaining categorical columns
cat_cols = ["MultipleLines", "InternetService", "Contract", "PaymentMethod"]
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

print(f"Cleaned shape: {df.shape}")
print(df.head())

# ─────────────────────────────────────────────
# STEP 3: EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────

print("\nRunning EDA...")

# ── 3.1 Churn Distribution ──
churn_counts = df["Churn"].value_counts()
plt.figure(figsize=(6, 5))
plt.bar(["Not Churned", "Churned"], churn_counts.values, color=["steelblue", "tomato"])
plt.title("Churn Distribution")
plt.ylabel("Number of Customers")
for i, v in enumerate(churn_counts.values):
    plt.text(i, v + 20, str(v), ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig(f"{VISUALS_PATH}churn_distribution.png")
plt.close()
print("Saved: churn_distribution.png")

# ── 3.2 Tenure Distribution by Churn ──
plt.figure(figsize=(10, 5))
df[df["Churn"] == 0]["tenure"].hist(bins=30, alpha=0.6, color="steelblue", label="Not Churned")
df[df["Churn"] == 1]["tenure"].hist(bins=30, alpha=0.6, color="tomato", label="Churned")
plt.title("Tenure Distribution by Churn")
plt.xlabel("Tenure (months)")
plt.ylabel("Number of Customers")
plt.legend()
plt.tight_layout()
plt.savefig(f"{VISUALS_PATH}tenure_by_churn.png")
plt.close()
print("Saved: tenure_by_churn.png")

# ── 3.3 Monthly Charges by Churn ──
plt.figure(figsize=(8, 5))
df.boxplot(column="MonthlyCharges", by="Churn", figsize=(8, 5))
plt.title("Monthly Charges by Churn")
plt.suptitle("")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Monthly Charges ($)")
plt.tight_layout()
plt.savefig(f"{VISUALS_PATH}monthly_charges_by_churn.png")
plt.close()
print("Saved: monthly_charges_by_churn.png")

# ── 3.4 Churn Rate by Senior Citizen ──
churn_by_senior = df.groupby("SeniorCitizen")["Churn"].mean() * 100
plt.figure(figsize=(6, 5))
churn_by_senior.plot(kind="bar", color=["steelblue", "tomato"])
plt.title("Churn Rate by Senior Citizen Status")
plt.xlabel("Senior Citizen (0 = No, 1 = Yes)")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{VISUALS_PATH}churn_by_senior.png")
plt.close()
print("Saved: churn_by_senior.png")

# ── 3.5 Churn Rate by Partner ──
churn_by_partner = df.groupby("Partner")["Churn"].mean() * 100
plt.figure(figsize=(6, 5))
churn_by_partner.plot(kind="bar", color=["steelblue", "tomato"])
plt.title("Churn Rate by Partner Status")
plt.xlabel("Has Partner (0 = No, 1 = Yes)")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{VISUALS_PATH}churn_by_partner.png")
plt.close()
print("Saved: churn_by_partner.png")

# ── 3.6 Churn Rate by Paperless Billing ──
churn_by_billing = df.groupby("PaperlessBilling")["Churn"].mean() * 100
plt.figure(figsize=(6, 5))
churn_by_billing.plot(kind="bar", color=["steelblue", "tomato"])
plt.title("Churn Rate by Paperless Billing")
plt.xlabel("Paperless Billing (0 = No, 1 = Yes)")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{VISUALS_PATH}churn_by_billing.png")
plt.close()
print("Saved: churn_by_billing.png")

# ── 3.7 Correlation Heatmap ──
numeric_df = df.select_dtypes(include="number")
plt.figure(figsize=(14, 10))
sns.heatmap(numeric_df.corr(), annot=False, cmap="coolwarm", linewidths=0.3)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{VISUALS_PATH}correlation_heatmap.png")
plt.close()
print("Saved: correlation_heatmap.png")

# ─────────────────────────────────────────────
# STEP 4: STATISTICAL ANALYSIS
# ─────────────────────────────────────────────

print("\nStatistical Analysis...")

churned     = df[df["Churn"] == 1]
not_churned = df[df["Churn"] == 0]

print("\nAverage Tenure:")
print(f"  Churned:     {churned['tenure'].mean():.2f} months")
print(f"  Not Churned: {not_churned['tenure'].mean():.2f} months")

print("\nAverage Monthly Charges:")
print(f"  Churned:     ${churned['MonthlyCharges'].mean():.2f}")
print(f"  Not Churned: ${not_churned['MonthlyCharges'].mean():.2f}")

print("\nAverage Total Charges:")
print(f"  Churned:     ${churned['TotalCharges'].mean():.2f}")
print(f"  Not Churned: ${not_churned['TotalCharges'].mean():.2f}")

print("\nTop correlations with Churn:")
corr = numeric_df.corr()["Churn"].drop("Churn").sort_values(key=abs, ascending=False)
print(corr.head(10).to_string())

# ─────────────────────────────────────────────
# STEP 5: SQL ANALYSIS
# ─────────────────────────────────────────────

print("\nLoading data into SQLite...")

# Use original (pre-encoded) data for SQL — easier to read
df_sql = pd.read_csv(DATA_PATH)
df_sql["TotalCharges"] = pd.to_numeric(df_sql["TotalCharges"], errors="coerce")
df_sql["TotalCharges"] = df_sql["TotalCharges"].fillna(df_sql["TotalCharges"].median())
df_sql["Churn_Flag"] = df_sql["Churn"].map({"Yes": 1, "No": 0})

conn = sqlite3.connect(DB_PATH)
df_sql.to_sql("telco", conn, if_exists="replace", index=False)
print("Data loaded.")

queries = {
    "Overall Churn Rate": """
        SELECT
            COUNT(*)                                        AS total_customers,
            SUM(Churn_Flag)                                 AS churned,
            ROUND(SUM(Churn_Flag) * 100.0 / COUNT(*), 2)   AS churn_rate_pct
        FROM telco
    """,
    "Churn Rate by Contract Type": """
        SELECT
            Contract,
            COUNT(*)                                        AS customers,
            SUM(Churn_Flag)                                 AS churned,
            ROUND(SUM(Churn_Flag) * 100.0 / COUNT(*), 2)   AS churn_rate_pct
        FROM telco
        GROUP BY Contract
        ORDER BY churn_rate_pct DESC
    """,
    "Churn Rate by Internet Service": """
        SELECT
            InternetService,
            COUNT(*)                                        AS customers,
            ROUND(SUM(Churn_Flag) * 100.0 / COUNT(*), 2)   AS churn_rate_pct
        FROM telco
        GROUP BY InternetService
        ORDER BY churn_rate_pct DESC
    """,
    "Churn Rate by Payment Method": """
        SELECT
            PaymentMethod,
            COUNT(*)                                        AS customers,
            ROUND(SUM(Churn_Flag) * 100.0 / COUNT(*), 2)   AS churn_rate_pct
        FROM telco
        GROUP BY PaymentMethod
        ORDER BY churn_rate_pct DESC
    """,
    "Avg Tenure and Charges by Churn": """
        SELECT
            Churn,
            ROUND(AVG(tenure), 2)           AS avg_tenure,
            ROUND(AVG(MonthlyCharges), 2)   AS avg_monthly_charges,
            ROUND(AVG(TotalCharges), 2)     AS avg_total_charges
        FROM telco
        GROUP BY Churn
    """,
    "Churn Rate by Senior Citizen": """
        SELECT
            SeniorCitizen,
            COUNT(*)                                        AS customers,
            ROUND(SUM(Churn_Flag) * 100.0 / COUNT(*), 2)   AS churn_rate_pct
        FROM telco
        GROUP BY SeniorCitizen
    """,
    "High Risk Customers": """
        SELECT COUNT(*) AS high_risk,
        ROUND(SUM(Churn_Flag) * 100.0 / COUNT(*), 2) AS churn_rate_pct
        FROM telco
        WHERE Contract = 'Month-to-month'
        AND tenure < 12
        AND MonthlyCharges > 60
    """,
    "Churn by Paperless Billing": """
        SELECT
            PaperlessBilling,
            COUNT(*)                                        AS customers,
            ROUND(SUM(Churn_Flag) * 100.0 / COUNT(*), 2)   AS churn_rate_pct
        FROM telco
        GROUP BY PaperlessBilling
    """,
    "Avg Charges by Contract Type": """
        SELECT
            Contract,
            ROUND(AVG(MonthlyCharges), 2)   AS avg_monthly_charges,
            ROUND(AVG(TotalCharges), 2)     AS avg_total_charges
        FROM telco
        GROUP BY Contract
    """,
    "Top 5 Churn Risk Segments": """
        SELECT
            Contract,
            InternetService,
            COUNT(*)                                        AS customers,
            ROUND(SUM(Churn_Flag) * 100.0 / COUNT(*), 2)   AS churn_rate_pct
        FROM telco
        GROUP BY Contract, InternetService
        HAVING customers > 50
        ORDER BY churn_rate_pct DESC
        LIMIT 5
    """
}

for name, query in queries.items():
    print(f"\n── {name} ──")
    try:
        result = pd.read_sql_query(query, conn)
        print(result.to_string(index=False))
    except Exception as e:
        print(f"  Skipped: {e}")

conn.close()

# ─────────────────────────────────────────────
# STEP 6: FEATURE ENGINEERING & MODEL PREP
# ─────────────────────────────────────────────

print("\nPreparing features for model...")

feature_cols = [c for c in df.columns if c != "Churn"]
print(f"Features used ({len(feature_cols)}): {feature_cols}")

X = df[feature_cols]
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"Training set: {X_train.shape[0]} rows")
print(f"Test set:     {X_test.shape[0]} rows")

# ─────────────────────────────────────────────
# STEP 7: LOGISTIC REGRESSION MODEL
# ─────────────────────────────────────────────

print("\nTraining logistic regression model...")

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)

y_pred      = model.predict(X_test_scaled)
y_pred_prob = model.predict_proba(X_test_scaled)[:, 1]

# ─────────────────────────────────────────────
# STEP 8: MODEL EVALUATION
# ─────────────────────────────────────────────

print("\nModel Evaluation:")
print(f"  Accuracy:  {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(f"  ROC-AUC:   {roc_auc_score(y_test, y_pred_prob):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Not Churned", "Churned"]))

# ── Confusion Matrix ──
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Not Churned", "Churned"],
            yticklabels=["Not Churned", "Churned"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(f"{VISUALS_PATH}confusion_matrix.png")
plt.close()
print("Saved: confusion_matrix.png")

# ── ROC Curve ──
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
auc_score   = roc_auc_score(y_test, y_pred_prob)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, color="steelblue", label=f"ROC Curve (AUC = {auc_score:.2f})")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Classifier")
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.savefig(f"{VISUALS_PATH}roc_curve.png")
plt.close()
print("Saved: roc_curve.png")

# ── Feature Importance ──
importance = pd.Series(model.coef_[0], index=feature_cols).sort_values(key=abs, ascending=False).head(15)

plt.figure(figsize=(10, 6))
importance.plot(kind="barh", color=["tomato" if v > 0 else "steelblue" for v in importance])
plt.title("Top 15 Feature Importance (Logistic Regression Coefficients)")
plt.xlabel("Coefficient Value")
plt.axvline(0, color="black", linewidth=0.8)
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(f"{VISUALS_PATH}feature_importance.png")
plt.close()
print("Saved: feature_importance.png")

# ─────────────────────────────────────────────
# STEP 9: EXPORT RESULTS
# ─────────────────────────────────────────────

print("\nExporting results...")

df.to_csv("data/cleaned_churn.csv", index=False)
print("Exported: data/cleaned_churn.csv")

results = X_test.copy()
results["Actual_Churn"]      = y_test.values
results["Predicted_Churn"]   = y_pred
results["Churn_Probability"] = y_pred_prob.round(4)
results.to_csv("data/churn_predictions.csv", index=False)
print("Exported: data/churn_predictions.csv")

print("\nAll done! Check the visuals/ and data/ folders.")

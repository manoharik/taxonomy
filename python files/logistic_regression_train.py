
import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# ==========================================
# 1. Load training dataset
# ==========================================

file_path = (
    r"E:\\Reidentification risk\Taxonomy\taxonomy paper\logistic regression data\training_data.csv"
)

df = pd.read_csv(file_path)

# ==========================================
# 2. Define component risk columns
# ==========================================

features = [
    "sample unique",
    "population_unique",
    "synthetic unique",
    "acquaintance_sample",
    "acqua_popul",
    "AI_based Risk",
    "linkable"
]

target = "Y"

# Convert columns to numeric
for col in features + [target]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove records without a valid outcome
df = df[df[target].isin([0, 1])].copy()

X = df[features]
y = df[target].astype(int)

# ==========================================
# 3. Identify constant columns
# ==========================================

constant_columns = [
    col for col in features
    if X[col].nunique(dropna=True) <= 1
]

# Retain only varying columns
retained_features = [
    col for col in features
    if col not in constant_columns
]

print("Constant columns:", constant_columns)
print("Retained columns:", retained_features)

print("\nOutcome distribution:")
print(y.value_counts())

# Check whether model training is meaningful
if y.nunique() != 2:
    raise ValueError("Y must contain both 0 and 1.")

if y.value_counts().min() < 10:
    print(
        "\nWARNING: Very few positive or negative outcomes. "
        "Estimated coefficients are exploratory and "
        "not reliable for predictive conclusions."
    )

# ==========================================
# 4. Prepare logistic regression model
# ==========================================

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("logistic", LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=5000
    ))
])

# ==========================================
# 5. Train model using all labelled records
# ==========================================

model.fit(X[retained_features], y)

# ==========================================
# 6. Extract model parameters
# ==========================================

lr = model.named_steps["logistic"]

beta_0 = lr.intercept_[0]

coefficients = lr.coef_[0]

coef_df = pd.DataFrame({
    "Component_Risk": retained_features,
    "Coefficient": coefficients,
    "Odds_Ratio": np.exp(coefficients)
})

print("\n========== MODEL PARAMETERS ==========")

print("Intercept:", beta_0)

print("\nCoefficients:")
print(coef_df.to_string(index=False))

# ==========================================
# 7. Calculate record-level total risk
# ==========================================

X_imputed = model.named_steps["imputer"].transform(
    X[retained_features]
)

z = beta_0 + np.dot(X_imputed, coefficients)

total_risk = 1 / (1 + np.exp(-z))

df["Linear_Predictor_z"] = z
df["Total_Risk"] = total_risk

# ==========================================
# 8. Export results
# ==========================================

coef_df.to_csv(
    "logistic_regression_coefficients.csv",
    index=False
)

df.to_csv(
    "training_data_with_total_risk.csv",
    index=False
)

joblib.dump(
    model,
    "reidentification_logistic_model.pkl"
)

print("\nGenerated files:")
print("1. logistic_regression_coefficients.csv")
print("2. training_data_with_total_risk.csv")
print("3. reidentification_logistic_model.pkl")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib


print("\n==========================")
print(" TRAINING ALL MODELS")
print("==========================\n")


# ---------------------------------------------------------
# SYNTHETIC HEART DISEASE DATASET
# ---------------------------------------------------------
def generate_heart_data(n=1500):
    np.random.seed(42)
    age = np.random.randint(29, 77, n)
    bp = np.random.randint(90, 200, n)
    chol = np.random.randint(150, 350, n)
    max_hr = np.random.randint(90, 200, n)
    fbs = np.random.randint(0, 2, n)

    # Simple risk pattern
    risk = (
        (age > 50) &
        (bp > 140) &
        (chol > 240) |
        (fbs == 1)
    ).astype(int)

    df = pd.DataFrame({
        "age": age,
        "bp": bp,
        "chol": chol,
        "max_hr": max_hr,
        "fbs": fbs,
        "disease": risk
    })
    return df



# ---------------------------------------------------------
# SYNTHETIC DIABETES DATASET
# ---------------------------------------------------------
def generate_diabetes_data(n=1500):
    np.random.seed(43)
    preg = np.random.randint(0, 10, n)
    glucose = np.random.randint(70, 250, n)
    bp = np.random.randint(50, 120, n)
    bmi = np.random.uniform(15, 45, n)

    risk = (
        (glucose > 150) |
        (bmi > 30)
    ).astype(int)

    df = pd.DataFrame({
        "preg": preg,
        "glucose": glucose,
        "bp": bp,
        "bmi": bmi,
        "disease": risk
    })
    return df



# ---------------------------------------------------------
# SYNTHETIC LIVER DISEASE DATASET
# ---------------------------------------------------------
def generate_liver_data(n=1500):
    np.random.seed(44)
    age = np.random.randint(20, 80, n)
    tb = np.random.uniform(0.2, 4.0, n)
    alkp = np.random.randint(70, 300, n)
    alat = np.random.randint(10, 200, n)
    asat = np.random.randint(10, 300, n)

    risk = (
        (tb > 1.5) |
        (alkp > 200) |
        (alat > 60) |
        (asat > 80)
    ).astype(int)

    df = pd.DataFrame({
        "age": age,
        "tb": tb,
        "alkp": alkp,
        "alat": alat,
        "asat": asat,
        "disease": risk
    })
    return df



# ---------------------------------------------------------
# GENERIC MODEL TRAINING FUNCTION
# ---------------------------------------------------------
def train_model(df, feature_cols, model_name):

    print(f"\n=== TRAINING {model_name.upper()} MODEL ===\n")

    X = df[feature_cols]
    y = df["disease"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Model
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        random_state=42
    )

    model.fit(X_train_scaled, y_train)

    preds = model.predict(X_test_scaled)

    print("Accuracy:", accuracy_score(y_test, preds))
    print("\nReport:\n", classification_report(y_test, preds))

    # Save artifacts
    joblib.dump(model, f"model_{model_name}.pkl")
    joblib.dump(scaler, f"scaler_{model_name}.pkl")

    print(f"Saved: model_{model_name}.pkl")
    print(f"Saved: scaler_{model_name}.pkl\n")


# ---------------------------------------------------------
# RUN TRAINING FOR ALL
# ---------------------------------------------------------

# HEART
heart_df = generate_heart_data()
train_model(
    heart_df,
    feature_cols=["age", "bp", "chol", "max_hr", "fbs"],
    model_name="heart"
)

# DIABETES
diabetes_df = generate_diabetes_data()
train_model(
    diabetes_df,
    feature_cols=["preg", "glucose", "bp", "bmi"],
    model_name="diabetes"
)

# LIVER
liver_df = generate_liver_data()
train_model(
    liver_df,
    feature_cols=["age", "tb", "alkp", "alat", "asat"],
    model_name="liver"
)

print("\n=================================")
print(" ALL MODELS TRAINED SUCCESSFULLY ")
print("=================================\n")

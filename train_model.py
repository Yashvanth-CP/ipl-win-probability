
import os
import joblib

from sklearn.metrics import (
    accuracy_score,
    log_loss,
    roc_auc_score
)

from ipl_win_prediction import (
    load_data,
    build_dataset,
    train_and_evaluate,
    FEATURES
)

# Load original IPL datasets
matches, balls = load_data(
    "archive/matches.csv",
    "archive/deliveries.csv"
)

# Prepare the training dataset
data = build_dataset(matches, balls)

print("Total records:", len(data))
print("Total matches:", data["match_id"].nunique())

# Train the existing Logistic Regression model
model, scaler, test_idx = train_and_evaluate(data)

# Evaluate on the existing test split
X_test = data.iloc[test_idx][FEATURES]
y_test = data.iloc[test_idx]["win"]

probabilities = model.predict_proba(
    scaler.transform(X_test)
)[:, 1]

metrics = {
    "accuracy": accuracy_score(
        y_test, probabilities > 0.5
    ),
    "log_loss": log_loss(y_test, probabilities),
    "roc_auc": roc_auc_score(y_test, probabilities)
}

# Create artifacts folder
os.makedirs("artifacts", exist_ok=True)

# Save model, scaler and evaluation metrics
joblib.dump(
    {
        "model": model,
        "scaler": scaler,
        "features": FEATURES,
        "metrics": metrics
    },
    "artifacts/ipl_model.joblib"
)

print("\nModel saved successfully!")
print("Location: artifacts/ipl_model.joblib")

print("\nFinal Evaluation:")
for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

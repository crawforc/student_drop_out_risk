# compare_models.py - compares the first model (no class weights) with the balanced model

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from ml.data import process_data
from ml.model import compute_model_metrics, inference

# ---- Load data and split it the same way as train_model.py ----
df = pd.read_csv("data/clean_student_data.csv")
train, test = train_test_split(df, test_size=0.20, random_state=42, stratify=df["dropout"])

X_train, y_train, encoder = process_data(train, training=True)
X_test, y_test, _ = process_data(test, training=False, encoder=encoder)

# ---- The two versions of the model ----
# Same settings, except class_weight
models = {
    "First model (no class weights)": RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42
    ),
    "Final model (balanced class weights)": RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42, class_weight="balanced"
    ),
}

# ---- Train and score each model ----
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = inference(model, X_test)
    accuracy, precision, recall, f1 = compute_model_metrics(y_test, preds)
    results.append({
        "model": name,
        "accuracy": round(accuracy, 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
    })

# ---- Show and save the comparison ----
comparison = pd.DataFrame(results)
print(comparison.to_string(index=False))
comparison.to_csv("model_comparison.csv", index=False)
print("Comparison saved as model_comparison.csv")
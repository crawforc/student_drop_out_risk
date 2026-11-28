# train_model.py - trains the dropout model, tests it, and saves it

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import train_model, compute_model_metrics, inference, save_model

# ---- Step 1: Load the clean data ----
df = pd.read_csv("data/clean_student_data.csv")

# ---- Step 2: Split into training data (80%) and test data (20%) ----
train, test = train_test_split(
    df,
    test_size=0.20,            # 20% of students are kept aside for testing
    random_state=42,           # same split every time
    stratify=df["dropout"],    # keep the 32% dropout rate in both groups
)
print("Training students:", len(train))
print("Test students:", len(test))

# ---- Step 3: Prepare the data for the model ----
# Training data: the encoder LEARNS the categories
X_train, y_train, encoder = process_data(train, training=True)

# Test data: the encoder REUSES what it learned
X_test, y_test, _ = process_data(test, training=False, encoder=encoder)

# ---- Step 4: Train the model ----
model = train_model(X_train, y_train)
print("Model trained")

# ---- Step 5: Save the model and the encoder ----
save_model(model, "model/model.pkl")
save_model(encoder, "model/encoder.pkl")
print("Model and encoder saved in the model folder")

# ---- Step 6: Test the model on students it has never seen ----
preds = inference(model, X_test)
accuracy, precision, recall, f1 = compute_model_metrics(y_test, preds)

print(f"Accuracy:  {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")
print(f"F1:        {f1:.3f}")

# ---- Step 7: Performance report charts ----
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from ml.data import NUMERIC_FEATURES, CATEGORICAL_FEATURES

# Chart A: Confusion matrix - shows right and wrong predictions in a 2x2 grid
ConfusionMatrixDisplay.from_predictions(
    y_test,
    preds,
    display_labels=["Stayed", "Dropped out"],
    cmap="Blues",
)
plt.title("Confusion matrix (test students)")
plt.savefig("charts/05_confusion_matrix.png", bbox_inches="tight")
plt.close()

# Chart B: Feature importance - which factors the model relied on most
feature_names = NUMERIC_FEATURES + list(encoder.get_feature_names_out(CATEGORICAL_FEATURES))
importance = pd.Series(model.feature_importances_, index=feature_names)
top10 = importance.sort_values().tail(10)   # the 10 most important, smallest first

plt.figure(figsize=(7, 5))
plt.barh(top10.index, top10, color="#2a78d6")
plt.title("Top 10 factors the model relies on")
plt.xlabel("Importance")
plt.savefig("charts/06_feature_importance.png", bbox_inches="tight")
plt.close()

print("Performance charts saved in the charts folder")

# ---- Step 8: Fairness report - check the model for each student group ----
from ml.model import performance_on_slice

# The columns that define the student groups we want to check
fairness_columns = [
    "gender",
    "nationality",
    "family_income_level",
    "first_generation",
    "disability_status",
    "international_student",
]

# An empty list to collect one row of results per group
results = []

# Loop through each column, then through each group in that column
for column in fairness_columns:
    for value in sorted(test[column].unique()):
        count, accuracy, precision, recall, f1 = performance_on_slice(
            test, column, value, model, encoder
        )
        results.append({
            "column": column,
            "group": value,
            "students": count,
            "accuracy": round(accuracy, 3),
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
        })

# Turn the list into a table, print it, and save it
fairness_report = pd.DataFrame(results)
print(fairness_report.to_string(index=False))
fairness_report.to_csv("fairness_report.csv", index=False)
print("Fairness report saved as fairness_report.csv")

# ---- Step 9: Baseline comparison ----
from sklearn.dummy import DummyClassifier

# Score the final model again with new names
model_accuracy, model_precision, model_recall, model_f1 = compute_model_metrics(y_test, preds)

# A "baseline" model that always predicts the most common answer (stayed = 0)
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
baseline_preds = baseline.predict(X_test)

base_accuracy, base_precision, base_recall, base_f1 = compute_model_metrics(y_test, baseline_preds)

# Precision is left out: the baseline never flags anyone, so precision has no meaning
print("Model vs baseline (predicts no one drops out):")
print(f"  Accuracy: {model_accuracy:.3f} vs {base_accuracy:.3f}")
print(f"  Recall:   {model_recall:.3f} vs {base_recall:.3f}")
print(f"  F1:       {model_f1:.3f} vs {base_f1:.3f}")

# ---- Step 10: Chi-square test for statistical significance ----
from scipy.stats import chi2_contingency
from sklearn.metrics import confusion_matrix

# Table of actual answers (rows) vs predictions (columns)
table = confusion_matrix(y_test, preds)
print("Confusion matrix (rows = actual, columns = predicted):")
print(table)

# Run the test
chi2, p_value, dof, expected = chi2_contingency(table)

# Check the test's requirement: every expected count should be at least 5
print("Smallest expected count:", round(expected.min(), 1), "(needs to be at least 5)")

print("Chi-square statistic:", round(chi2, 1))
if p_value < 0.001:
    print("p-value: less than 0.001")
else:
    print("p-value:", round(p_value, 3))

# Compare the p-value to the 0.05 significance level
if p_value < 0.05:
    print("Result: p < 0.05, so the result is statistically significant.")
    print("The model's predictions are significantly related to actual dropout.")
else:
    print("Result: p >= 0.05, so the result is not statistically significant.")

# ---- Step 11: Practical significance checks ----
print("Practical significance checks:")

# Recall of at least 75%, and higher than the baseline
print(f"  Recall: {model_recall:.3f} (target: at least 0.75, baseline: {base_recall:.3f})")
if model_recall >= 0.75 and model_recall > base_recall:
    print("     Met")
else:
    print("     Not met")

# Flagged students drop out at a higher rate than students overall
overall_dropout_rate = y_test.mean()
print(f"  Precision: {model_precision:.3f} vs overall dropout rate: {overall_dropout_rate:.3f}")
if model_precision > overall_dropout_rate:
    print("     Met: flagged students are more likely to drop out than students overall")
else:
    print("     Not met")

# The top 5 factors (decide how many are things a school can act on)
print("  Top 5 factors the model relies on:")
top5 = importance.sort_values(ascending=False).head(5)
for factor, score in top5.items():
    print(f"     {factor}: {score:.3f}")

# Recall for every group within 10 percentage points of overall recall
fairness_report["recall_gap"] = (fairness_report["recall"] - model_recall).round(3)
fairness_report["within_10_points"] = fairness_report["recall_gap"].abs() <= 0.10
fairness_report.to_csv("fairness_report.csv", index=False)

groups_outside = fairness_report[fairness_report["within_10_points"] == False]
print(f"  Groups outside 10 points of overall recall: {len(groups_outside)}")
if len(groups_outside) == 0:
    print("     Met: every group is within 10 points")
else:
    print("     Not met for these groups:")
    print(groups_outside[["column", "group", "recall", "recall_gap"]].to_string(index=False))
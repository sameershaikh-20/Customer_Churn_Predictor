"""Run basic data checks, EDA, model comparison, and test evaluation."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from model import (
    choose_and_train_model,
    compare_models,
    load_data,
    make_lift_table,
    split_data,
)

OUTPUT_FOLDER = Path(__file__).parent / "outputs"
OUTPUT_FOLDER.mkdir(exist_ok=True)

# 1. Load and check the data.
data, features, target, monthly_bill = load_data()
print("Dataset shape:", data.shape)
print("Missing values:", data.isna().sum().sum())
print("Duplicate rows:", data.duplicated().sum())
print("Customers who left:", int(target.sum()))
print("Churn rate:", f"{target.mean():.1%}")

# 2. Simple EDA: compare churn groups and important features.
print("\nAverage feature values by churn label:")
print(features.groupby(target).mean().T.round(2))

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
target.value_counts().rename({0: "Stayed", 1: "Left"}).plot.bar(
    ax=axes[0, 0], title="Customers who stayed or left", rot=0
)
for axis, column in [
    (axes[0, 1], "CustServ Calls"),
    (axes[1, 0], "Int'l Plan"),
]:
    target.groupby(features[column]).mean().plot.bar(
        ax=axis, title=f"Churn rate by {column}", rot=0
    )
for label, group_name in [(0, "Stayed"), (1, "Left")]:
    axes[1, 1].hist(
        features.loc[target == label, "Day Mins"],
        bins=30,
        alpha=0.6,
        density=True,
        label=group_name,
    )
axes[1, 1].set_title("Daytime minutes")
axes[1, 1].legend()
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "eda_charts.png", dpi=150)
plt.close()

# 3. Split data before comparing models. The test set stays unseen until the end.
X_train, X_test, y_train, y_test = split_data(features, target)
comparison = compare_models(X_train, y_train)
print("\nFive-fold model comparison:")
print(comparison)
comparison.to_csv(OUTPUT_FOLDER / "model_comparison.csv")

# 4. Select the model using average precision, then evaluate it on test data.
best_name, best_model = choose_and_train_model(X_train, y_train, comparison)
churn_probabilities = best_model.predict_proba(X_test)[:, 1]
predicted_labels = (churn_probabilities >= 0.50).astype(int)

print("\nSelected model:", best_name)
print("Test ROC-AUC:", round(roc_auc_score(y_test, churn_probabilities), 3))
print("Test PR-AUC:", round(average_precision_score(y_test, churn_probabilities), 3))
print("Confusion matrix:")
print(confusion_matrix(y_test, predicted_labels))
print("Classification report:")
print(classification_report(y_test, predicted_labels, digits=2))

lift_results = make_lift_table(y_test, churn_probabilities)
print("Lift table:")
print(lift_results.to_string(index=False))
lift_results.to_csv(OUTPUT_FOLDER / "lift_table.csv", index=False)

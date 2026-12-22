"""Simple machine-learning steps for the Customer Churn Predictor."""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_FILE = Path(__file__).parent / "churn.csv"
CHARGE_COLUMNS = ["Day Charge", "Eve Charge", "Night Charge", "Intl Charge"]


def load_data():
    """Read the CSV, prepare the target, and keep useful input features."""
    data = pd.read_csv(DATA_FILE)

    # The target is 1 when the customer left and 0 when the customer stayed.
    target = data["Churn?"].str.startswith("True").astype(int)

    # Use the bill for the business calculation in the app.
    monthly_bill = data[CHARGE_COLUMNS].sum(axis=1)

    # Remove personal identifiers and charge columns that repeat minute data.
    features = data.drop(
        columns=["State", "Area Code", "Phone", "Churn?"] + CHARGE_COLUMNS
    ).copy()

    # Machine-learning models need numbers, so convert yes/no to 1/0.
    features["Int'l Plan"] = (features["Int'l Plan"] == "yes").astype(int)
    features["VMail Plan"] = (features["VMail Plan"] == "yes").astype(int)

    return data, features, target, monthly_bill


def split_data(features, target):
    """Keep 80% for training and 20% for final testing."""
    return train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=42,
        stratify=target,
    )


def make_models():
    """Create three beginner-friendly models to compare."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=20, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
    }


def compare_models(train_features, train_target):
    """Compare models using five-fold cross-validation on training data only."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for model_name, model in make_models().items():
        scores = cross_validate(
            model,
            train_features,
            train_target,
            cv=folds,
            scoring=["average_precision", "roc_auc", "precision", "recall"],
        )
        results[model_name] = {
            "Average precision": scores["test_average_precision"].mean(),
            "ROC-AUC": scores["test_roc_auc"].mean(),
            "Precision": scores["test_precision"].mean(),
            "Recall": scores["test_recall"].mean(),
        }

    return pd.DataFrame(results).T.round(3)


def choose_and_train_model(train_features, train_target, comparison):
    """Train the model with the best average precision score."""
    best_name = comparison["Average precision"].idxmax()
    best_model = make_models()[best_name]
    best_model.fit(train_features, train_target)
    return best_name, best_model


def make_lift_table(actual_labels, churn_probabilities):
    """Show how many actual churners appear near the top of the ranked list."""
    ranked_labels = actual_labels.iloc[churn_probabilities.argsort()[::-1]]
    total_churn_rate = actual_labels.mean()
    rows = []

    for percentage in [5, 10, 20, 30, 50]:
        number_to_contact = max(1, round(len(actual_labels) * percentage / 100))
        churners_found = int(ranked_labels.iloc[:number_to_contact].sum())
        precision = churners_found / number_to_contact
        recall = churners_found / actual_labels.sum()
        lift = precision / total_churn_rate if total_churn_rate else 0

        rows.append({
            "Top customers (%)": percentage,
            "Customers selected": number_to_contact,
            "Actual churners found": churners_found,
            "Precision": precision,
            "Recall": recall,
            "Lift": lift,
        })

    return pd.DataFrame(rows).round(2)


def explain_main_reason(model, customer_rows, typical_values):
    """Give an indicative reason by checking one feature at a time."""
    original_risk = model.predict_proba(customer_rows)[:, 1]
    risk_reduction = {}

    for column in customer_rows.columns:
        changed_rows = customer_rows.copy()
        changed_rows[column] = typical_values[column]
        changed_risk = model.predict_proba(changed_rows)[:, 1]
        risk_reduction[column] = original_risk - changed_risk

    reductions = pd.DataFrame(risk_reduction, index=customer_rows.index)
    largest_reduction = reductions.max(axis=1)
    main_reason = reductions.idxmax(axis=1)

    # A very small difference is not a useful single explanation.
    return main_reason.where(largest_reduction > 0.01, "No single clear reason")

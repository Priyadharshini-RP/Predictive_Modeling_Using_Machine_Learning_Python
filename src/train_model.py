from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


PROJECT_FOLDER = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_FOLDER / "data" / "customer_purchase_data.csv"
OUTPUT_FOLDER = PROJECT_FOLDER / "outputs"

FEATURE_COLUMNS = [
    "Age",
    "Monthly_Spend",
    "Visits_Per_Month",
    "Days_Since_Last_Visit",
    "Discount_Used",
    "Support_Calls",
]
TARGET_COLUMN = "Purchased"


def load_data():
    print("\\nSTEP 1: Loading dataset")
    data = pd.read_csv(DATA_FILE)

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in data.columns]

    if missing_columns:
        raise ValueError(
            "Dataset is missing these required columns: "
            + ", ".join(missing_columns)
        )

    data = data[required_columns].dropna()
    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(int)

    if not set(data[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Purchased must contain only 0 and 1 values.")

    print("Dataset loaded successfully.")
    print("Rows and columns:", data.shape)
    print("\\nFirst five rows:")
    print(data.head())
    print("\\nTarget count:")
    print(data[TARGET_COLUMN].value_counts())
    return data


def train_and_evaluate(data):
    print("\\nSTEP 2: Splitting data into training and testing sets")
    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=5,
            random_state=42,
        ),
    }

    results = []
    trained_models = {}
    probabilities = {}

    print("\\nSTEP 3: Training and evaluating models")
    for model_name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probability = model.predict_proba(X_test)[:, 1]

        results.append({
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1_Score": f1_score(y_test, predictions, zero_division=0),
            "ROC_AUC": roc_auc_score(y_test, probability),
        })

        trained_models[model_name] = model
        probabilities[model_name] = probability

        matrix = confusion_matrix(y_test, predictions)
        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=["Not Purchased", "Purchased"],
        )
        display.plot(cmap="Blues", values_format="d")
        plt.title("Confusion Matrix - " + model_name)
        plt.tight_layout()
        safe_name = model_name.lower().replace(" ", "_")
        plt.savefig(OUTPUT_FOLDER / f"confusion_matrix_{safe_name}.png", dpi=150)
        plt.close()

        print(f"\\n{model_name}")
        print("Accuracy:", round(accuracy_score(y_test, predictions), 3))
        print(classification_report(y_test, predictions, zero_division=0))

    results_df = pd.DataFrame(results).sort_values(
        by="ROC_AUC",
        ascending=False,
    )
    results_df.to_csv(OUTPUT_FOLDER / "model_comparison.csv", index=False)

    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]
    joblib.dump(best_model, OUTPUT_FOLDER / "best_model.joblib")

    best_predictions = best_model.predict(X_test)
    report = classification_report(
        y_test,
        best_predictions,
        target_names=["Not Purchased", "Purchased"],
        zero_division=0,
    )
    with open(OUTPUT_FOLDER / "classification_report.txt", "w", encoding="utf-8") as file:
        file.write("BEST MODEL: " + best_name + "\\n\\n")
        file.write(report)
        file.write("\\nMODEL COMPARISON\\n")
        file.write(results_df.to_string(index=False))

    print("\\nModel comparison:")
    print(results_df.to_string(index=False))
    print("\\nBest model based on ROC-AUC:", best_name)

    return trained_models, probabilities, X_test, y_test, best_name


def create_roc_curve(probabilities, y_test):
    plt.figure(figsize=(8, 6))

    for model_name, probability in probabilities.items():
        false_positive_rate, true_positive_rate, _ = roc_curve(
            y_test,
            probability,
        )
        auc_value = roc_auc_score(y_test, probability)
        plt.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"{model_name} (AUC = {auc_value:.2f})",
        )

    plt.plot([0, 1], [0, 1], linestyle="--", label="Random Guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / "roc_curve.png", dpi=150)
    plt.close()


def create_feature_importance(trained_models, best_name):
    best_model = trained_models[best_name]

    if best_name == "Random Forest":
        importance = best_model.feature_importances_
    elif best_name == "Decision Tree":
        importance = best_model.feature_importances_
    else:
        importance = abs(best_model.named_steps["model"].coef_[0])

    importance_data = pd.DataFrame({
        "Feature": FEATURE_COLUMNS,
        "Importance": importance,
    }).sort_values("Importance", ascending=True)

    plt.figure(figsize=(8, 5))
    plt.barh(importance_data["Feature"], importance_data["Importance"])
    plt.xlabel("Importance")
    plt.title("Feature Importance - " + best_name)
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / "feature_importance.png", dpi=150)
    plt.close()


def main():
    OUTPUT_FOLDER.mkdir(exist_ok=True)
    print("=" * 55)
    print("THIRANEX TASK 2 - PREDICTIVE MODELING")
    print("=" * 55)

    data = load_data()
    trained_models, probabilities, X_test, y_test, best_name = train_and_evaluate(data)
    create_roc_curve(probabilities, y_test)
    create_feature_importance(trained_models, best_name)

    print("\\nSTEP 4: Project completed successfully")
    print("All charts, reports and the trained model are saved in the outputs folder.")
    print("Best model:", best_name)


if __name__ == "__main__":
    main()

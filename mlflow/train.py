import os
import time
import mlflow
import mlflow.sklearn

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ---------------------------------------------------
# MLflow Configuration
# ---------------------------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Create or use this experiment
mlflow.set_experiment("Iris Classification")

print("Tracking URI :", mlflow.get_tracking_uri())

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

iris = load_iris()

X_train, X_test, y_train, y_test = train_test_split(
    iris.data,
    iris.target,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------------------
# Hyperparameter combinations
# ---------------------------------------------------

experiments = [
    {"n_estimators": 10, "max_depth": 2},
    {"n_estimators": 50, "max_depth": 5},
    {"n_estimators": 100, "max_depth": 10},
]

# ---------------------------------------------------
# Run Experiments
# ---------------------------------------------------

for exp in experiments:

    with mlflow.start_run(run_name=f"RF_{exp['n_estimators']}_{exp['max_depth']}") as run:

        print("=" * 60)
        print("Run ID       :", run.info.run_id)
        print("Experiment ID:", run.info.experiment_id)

        start = time.time()

        model = RandomForestClassifier(
            n_estimators=exp["n_estimators"],
            max_depth=exp["max_depth"],
            random_state=42
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        end = time.time()

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test,
            predictions,
            average="weighted"
        )
        recall = recall_score(
            y_test,
            predictions,
            average="weighted"
        )
        f1 = f1_score(
            y_test,
            predictions,
            average="weighted"
        )

        # ---------------- Parameters ----------------

        mlflow.log_param("n_estimators", exp["n_estimators"])
        mlflow.log_param("max_depth", exp["max_depth"])
        mlflow.log_param("dataset", "Iris")
        mlflow.log_param("algorithm", "RandomForest")

        # ---------------- Metrics ----------------

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("training_time", end - start)

        # ---------------- Tags ----------------

        mlflow.set_tag("Author", "Vishwak")
        mlflow.set_tag("Framework", "Scikit-Learn")
        mlflow.set_tag("Purpose", "MLflow Demo")

        # ---------------- Confusion Matrix ----------------

        cm = confusion_matrix(y_test, predictions)

        with open("confusion_matrix.txt", "w") as f:
            f.write(str(cm))

        mlflow.log_artifact("confusion_matrix.txt")

        # ---------------- Classification Report ----------------

        report = classification_report(y_test, predictions)

        with open("classification_report.txt", "w") as f:
            f.write(report)

        mlflow.log_artifact("classification_report.txt")

        # ---------------- Predictions ----------------

        with open("predictions.txt", "w") as f:
            for actual, pred in zip(y_test, predictions):
                f.write(f"Actual={actual}  Predicted={pred}\n")

        mlflow.log_artifact("predictions.txt")

        # ---------------- Model ----------------

        mlflow.sklearn.log_model(model, "random_forest_model")

        print(f"Accuracy : {accuracy:.4f}")
        print("Run Completed Successfully\n")

print("\nAll experiments completed.")
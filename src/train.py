import argparse
import mlflow
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, recall_score
from sklearn.model_selection import train_test_split

# Model features (v3): numeric + age_group + binary medication flags. IDs left out on purpose.
FEATURES = [
    "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses", "age_group",
    "diabetesMed", "change",                          
]


def load_data(path):
    return pd.read_csv(path)


def split_data(df):
    X = df[FEATURES]
    y = df["target"]                                         # Blank 1: the column we predict
    return train_test_split(X, y, test_size=0.3,          # Blank 2: 30% for testing
                            random_state=0, stratify=y)


def train_model(X_train, y_train, reg_rate):
    mlflow.log_param("reg_rate", reg_rate)
    model = LogisticRegression(C=1 / reg_rate,
                               class_weight="balanced",        # Blank 3: handles the 11% imbalance
                               max_iter=1000)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_scores = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_scores)
    recall = recall_score(y_test, y_pred)

    mlflow.log_metric("AUC", auc)                                # Blank 4: log a number result
    mlflow.log_metric("Recall", recall)
    print(f"AUC: {auc:.3f}  Recall: {recall:.3f}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training_data", type=str)
    parser.add_argument("--reg_rate", type=float, default=0.01)   # Blank 5: a decimal number type
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    df = load_data(args.training_data)                              # Blank 6: which argument holds the file?
    X_train, X_test, y_train, y_test = split_data(df)

    with mlflow.start_run():
        model = train_model(X_train, y_train, args.reg_rate)
        evaluate_model(model, X_test, y_test)
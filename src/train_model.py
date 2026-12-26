"""
Model training module for the Customer Churn Prediction system.

Trains and compares multiple classifiers, handles class imbalance,
selects the best model, and persists it for inference.
"""

import logging
import os
import json
import joblib
import yaml
import numpy as np
import pandas as pd
from datetime import datetime

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_model_zoo() -> dict:
    """Return all candidate models with default hyperparameters."""
    return {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
        "DecisionTree": DecisionTreeClassifier(
            class_weight="balanced", max_depth=8, random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", max_depth=10,
            min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=6,
            scale_pos_weight=3, use_label_encoder=False,
            eval_metric="logloss", random_state=42
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=6,
            class_weight="balanced", random_state=42, verbose=-1
        ),
    }


def apply_smote(X_train: np.ndarray, y_train: np.ndarray, random_state: int = 42):
    """Oversample minority class (churners) to balance training data."""
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    logger.info(f"SMOTE: {X_train.shape[0]} -> {X_res.shape[0]} samples | Churn rate: {y_res.mean():.2%}")
    return X_res, y_res


def train_and_evaluate_models(X_train, y_train, preprocessor, cv_folds=5, random_state=42):
    """Compare candidates exclusively on untouched validation folds."""
    models = get_model_zoo()
    cv = StratifiedKFold(cv_folds, shuffle=True, random_state=random_state)
    scoring = {"Recall": "recall", "Precision": "precision", "F1": "f1", "ROC_AUC": "roc_auc"}
    results = []
    for name, model in models.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=random_state)),
            ("classifier", model),
        ])
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring, error_score="raise")
        means = {metric: scores["test_" + metric].mean() for metric in scoring}
        results.append({"Model": name, **means, "CV_Recall_Mean": means["Recall"],
                        "CV_Recall_Std": scores["test_Recall"].std()})
    return pd.DataFrame(results).sort_values(
        ["CV_Recall_Mean", "CV_Recall_Std"], ascending=[False, True]
    ), models


def save_model(model, path: str = "models/churn_model.pkl") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    logger.info(f"Saved model to {path}")


def load_model(path: str = "models/churn_model.pkl"):
    model = joblib.load(path)
    logger.info(f"Loaded model from {path}")
    return model


def save_training_metadata(metadata: dict, path: str = "models/training_metadata.json") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Saved training metadata to {path}")


def run_training_pipeline(config_path: str = "config.yaml"):
    """Full training pipeline: load data -> engineer features -> train -> save."""
    import sys
    sys.path.insert(0, ".")
    from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score, accuracy_score
    from src.feature_engineering import (
        add_engineered_features, build_preprocessing_pipeline, get_feature_lists, save_pipeline
    )

    config = load_config(config_path)
    random_state = config["data"]["random_state"]
    test_size = config["data"]["test_size"]
    cv_folds = config["model"]["cv_folds"]

    # Load processed data
    df = pd.read_csv(config["data"]["processed_path"])
    logger.info(f"Loaded processed data: {df.shape}")

    target = config["data"]["target_column"]
    y = df[target]
    X = df.drop(columns=[target, config["data"]["customer_id_column"]], errors="ignore")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    # Only row-local, fixed rules are applied outside the fold pipelines.
    X_train = add_engineered_features(X_train)
    numerical, categorical = get_feature_lists(config)
    preprocessor = build_preprocessing_pipeline(numerical, categorical)
    results_df, models = train_and_evaluate_models(
        X_train, y_train, preprocessor, cv_folds, random_state
    )
    print("\n===== Cross-validation means =====")
    print(results_df.to_string(index=False))
    best_name = results_df.iloc[0]["Model"]
    best_model = models[best_name]
    transformed = preprocessor.fit_transform(X_train)
    X_train_res, y_train_res = apply_smote(transformed, y_train, random_state)
    best_model.fit(X_train_res, y_train_res)
    encoder = preprocessor.named_transformers_["cat"]["encoder"]
    feature_names = numerical + list(encoder.get_feature_names_out(categorical))

    # Evaluate once after selection. Only the fitted transformer and classifier ship.
    X_test = preprocessor.transform(add_engineered_features(X_test))
    predicted = best_model.predict(X_test)
    metrics = {
        "Model": best_name,
        "Recall": recall_score(y_test, predicted),
        "Precision": precision_score(y_test, predicted),
        "F1": f1_score(y_test, predicted),
        "ROC_AUC": roc_auc_score(y_test, best_model.predict_proba(X_test)[:, 1]),
        "Accuracy": accuracy_score(y_test, predicted),
        "CV_Recall_Mean": float(results_df.iloc[0]["CV_Recall_Mean"]),
        "CV_Recall_Std": float(results_df.iloc[0]["CV_Recall_Std"]),
    }
    save_pipeline(preprocessor, config["model"]["pipeline_path"])
    save_model(best_model, config["model"]["path"])

    # Save metadata
    metadata = {
        "model_type": best_name,
        "model_version": config["api"]["model_version"],
        "training_date": datetime.now().isoformat(),
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "training_samples": int(X_train_res.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "churn_rate": float(y.mean()),
        "metrics": metrics,
        "cross_validation": results_df.to_dict("records"),
    }
    save_training_metadata(metadata)

    return best_model, results_df, X_test, y_test, feature_names


if __name__ == "__main__":
    model, results, X_test, y_test, feat_names = run_training_pipeline()
    print("\nTraining complete. Model saved to models/churn_model.pkl")

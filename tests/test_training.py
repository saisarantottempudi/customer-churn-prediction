import pandas as pd
from src.feature_engineering import create_customer_value_segment


def test_segment_independent_of_other_rows():
    frame = pd.DataFrame({"tenure": [2, 72], "MonthlyCharges": [30, 120]})
    assert (create_customer_value_segment(frame.iloc[:1]).customer_value_segment.iloc[0]
            == create_customer_value_segment(frame).customer_value_segment.iloc[0])


def test_holdout_never_fitted_and_smote_only_receives_fold_training_rows(monkeypatch, tmp_path):
    from imblearn.over_sampling import SMOTE
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from src import train_model as training

    config = training.load_config()
    config["model"]["cv_folds"] = 3
    config["model"]["path"] = str(tmp_path / "classifier.pkl")
    config["model"]["pipeline_path"] = str(tmp_path / "transform.pkl")
    data = pd.DataFrame({col: ["unknown"] * 120 for col in config["features"]["categorical"]})
    data["tenure"] = range(1, 121)
    data["MonthlyCharges"] = 50
    data["TotalCharges"] = data.tenure * 50
    data["Churn"] = [0, 0, 0, 1] * 30
    fit_rows, test_rows = train_test_split(
        data, test_size=0.2, random_state=42, stratify=data.Churn
    )
    data.loc[test_rows.index, "Contract"] = "holdout-only"
    config["data"]["processed_path"] = str(tmp_path / "input.csv")
    data.to_csv(config["data"]["processed_path"], index=False)
    monkeypatch.setattr(training, "load_config", lambda path: config)
    monkeypatch.setattr(training, "get_model_zoo", lambda: {"lr": LogisticRegression()})
    monkeypatch.setattr(training, "save_training_metadata", lambda metadata: None)

    fits, samples = [], []
    original_fit = ColumnTransformer.fit_transform
    original_sample = SMOTE.fit_resample

    def track_fit(self, X, *args, **kwargs):
        fits.append(set(X.index))
        return original_fit(self, X, *args, **kwargs)

    def track_sample(self, X, y, **kwargs):
        samples.append(set(y.index))
        return original_sample(self, X, y, **kwargs)

    monkeypatch.setattr(ColumnTransformer, "fit_transform", track_fit)
    monkeypatch.setattr(SMOTE, "fit_resample", track_sample)
    _, _, _, y_test, features = training.run_training_pipeline()
    cv = StratifiedKFold(3, shuffle=True, random_state=42)
    expected = [set(fit_rows.index[idx]) for idx, _ in cv.split(fit_rows, fit_rows.Churn)]
    assert fits == samples == expected + [set(fit_rows.index)]
    assert set(y_test.index) == set(test_rows.index)
    assert "Contract_holdout-only" not in features

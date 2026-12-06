"""Export the fitted scikit-learn pipeline parameters for the static browser demo."""

import json
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parent
model = joblib.load(ROOT / "outputs" / "purchase_prediction_logreg.joblib")
prep = model.named_steps["preprocess"]
numeric_columns = list(prep.transformers_[0][2])
categorical_columns = list(prep.transformers_[1][2])
numeric_pipe = prep.named_transformers_["numeric"]
categorical_pipe = prep.named_transformers_["categorical"]
onehot = categorical_pipe.named_steps["onehot"]
classifier = model.named_steps["logistic_regression"]

numeric = []
for i, name in enumerate(numeric_columns):
    numeric.append({
        "name": name,
        "median": float(numeric_pipe.named_steps["impute"].statistics_[i]),
        "lower": float(numeric_pipe.named_steps["cap_outliers"].lower_[i]),
        "upper": float(numeric_pipe.named_steps["cap_outliers"].upper_[i]),
        "mean": float(numeric_pipe.named_steps["scale"].mean_[i]),
        "scale": float(numeric_pipe.named_steps["scale"].scale_[i]),
    })

categorical = []
for i, name in enumerate(categorical_columns):
    all_categories = [str(value) for value in onehot.categories_[i]]
    drop_index = int(onehot.drop_idx_[i]) if onehot.drop_idx_ is not None else None
    categorical.append({
        "name": name,
        "mode": str(categorical_pipe.named_steps["impute"].statistics_[i]),
        "categories": all_categories,
        "encoded_categories": [value for j, value in enumerate(all_categories) if j != drop_index],
    })

payload = {
    "model": "Logistic Regression",
    "threshold": 0.5,
    "intercept": float(classifier.intercept_[0]),
    "coefficients": [float(value) for value in classifier.coef_[0]],
    "numeric": numeric,
    "categorical": categorical,
}

feature_count = len(numeric) + sum(len(item["encoded_categories"]) for item in categorical)
if feature_count != len(payload["coefficients"]):
    raise ValueError(f"Export feature count {feature_count} does not match coefficient count {len(payload['coefficients'])}")

destination = ROOT / "docs" / "model.json"
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"Exported {feature_count} fitted features to {destination}")

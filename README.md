# E-commerce Customer Purchase Prediction

This project trains a binary Logistic Regression model to estimate the probability that an e-commerce browsing session ends in a purchase. It uses the supplied 10,000-row dataset and predicts `Purchase` (`1` = purchase, `0` = no purchase).

## Results

The stratified 80/20 split produced 8,000 training and 2,000 test rows. The test set metrics at the default 0.50 probability threshold were:

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---:|---:|---:|---:|---:|
| 0.7025 | 0.7254 | 0.8704 | 0.7913 | 0.7400 |

The model catches 1,128 of 1,296 purchasers (87.0% recall), while it flags 427 of 704 non-purchasers as buyers. This favors finding likely buyers, but means campaign teams should account for false-positive outreach cost. See [Project_Report.md](Project_Report.md) for interpretation and recommendations.

## Dataset and preprocessing

The data contains 10,000 rows, 17 customer/session predictors, `Customer_ID`, and the `Purchase` target. Purchase prevalence is 64.8%; there are no exact duplicate rows and 2,514 missing cells across 11 columns. `Customer_ID` is excluded from model features.

The script splits the data before fitting preprocessing. Numeric features use median imputation, IQR-based capping, and standard scaling. Categorical features use most-frequent imputation and one-hot encoding. All transforms and Logistic Regression are kept in one scikit-learn pipeline. The saved model artifact includes the custom `IQRCapper` class in `model_components.py`; keep both Python files together when loading it.

## Trained model

Open the [trained Logistic Regression pipeline (`.joblib`) on GitHub](https://github.com/drviper59/ecommerce-customer-purchase-prediction/blob/main/outputs/purchase_prediction_logreg.joblib). The file page has a **Download raw file** button. The artifact includes preprocessing and probability scoring; keep `model_components.py` in the project directory when loading it.

## Browser demo

Try the [live purchase probability demo](https://drviper59.github.io/ecommerce-customer-purchase-prediction/). It scores sessions in the browser using the fitted Logistic Regression parameters; form values stay in the browser. The page provides a decision-threshold control and links back to this source repository.

After retraining the Python model, regenerate the browser parameters with `python export_web_model.py` and publish the updated `docs/model.json` with `docs/index.html`.

## Run it

Requires Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
python purchase_prediction.py
```

By default, the script reads `data/raw/Ecommerce_Purchase_Prediction_DataSet.csv` and writes model outputs under `outputs/`. Override either path with:

```bash
python purchase_prediction.py --data path/to/data.csv --output path/to/output
```

The output folder contains EDA summaries and plots, test customer probabilities, a classification report, confusion matrix, ROC curve, coefficient table, JSON summary, and `purchase_prediction_logreg.joblib`.

To load the trained estimator from this project directory:

```python
import joblib
import pandas as pd

model = joblib.load("outputs/purchase_prediction_logreg.joblib")
session = pd.DataFrame([{
    "Age": 29, "Gender": "Female", "Device_Type": "Mobile",
    "Traffic_Source": "Email", "Membership_Type": "Premium",
    "Payment_Method": "UPI", "Session_Duration_Min": 14.5,
    "Pages_Viewed": 9, "Products_Viewed": 6, "Cart_Items": 2,
    "Cart_Value_INR": 2400, "Discount_Percent": 10,
    "Previous_Orders": 4, "Days_Since_Last_Visit": 2,
    "Email_Open_Rate": 0.7, "Customer_Rating": 4.2,
    "Returns_Last_Year": 0,
}])
purchase_probability = model.predict_proba(session)[0, 1]
print(f"Purchase probability: {purchase_probability:.1%}")
```

## Project origin

The directory organization follows the conventions of [DrivenData's cookiecutter-data-science](https://github.com/drivendataorg/cookiecutter-data-science), distributed under the MIT License (see [LICENSE](LICENSE)). The model code is an original implementation for the supplied dataset and project brief. A related public project was reviewed for context but not copied because it has no license file. The supplied CSV did not include a separate data license; the template's MIT license does not establish rights to redistribute third-party data.

## Caution

This is a predictive baseline on one supplied dataset and a single random holdout. Coefficients and category-level purchase rates describe associations; they do not establish that a marketing action causes conversion. Choose campaign thresholds using outreach costs and validate on future sessions before operational use.

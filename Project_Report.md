# E-commerce Customer Purchase Prediction

## Executive summary

This project uses Logistic Regression to estimate whether a customer browsing session will end in a purchase. On a stratified 20% holdout of the supplied 10,000 records, the model reached 70.25% accuracy and 0.74 ROC-AUC. At a 0.50 threshold it achieved 87.04% recall and 72.54% precision. The model is more useful for surfacing likely buyers than for confidently ruling out non-buyers.

## Problem and data

The target is `Purchase` (`1` purchase, `0` no purchase). The dataset has 10,000 records, 17 predictive columns and one customer identifier. Purchase prevalence is 64.8%, there are no exact duplicate rows, and 2,514 cells are missing. Missing values occur in numeric and categorical features; the identifier is dropped from training.

The dataset describes customer and browsing information such as membership, traffic source, device, session engagement, cart size/value, prior orders, and payment method. These are session-level associations and should be available at the moment a score is requested.

## Method

1. Split the records into 8,000 training and 2,000 test rows with stratification and random seed 42.
2. Fit numeric median imputation, IQR outlier capping, and standard scaling on the training fold only.
3. Fit categorical most-frequent imputation and one-hot encoding on the training fold only.
4. Fit Logistic Regression (`max_iter=2000`) in the same scikit-learn pipeline.
5. Evaluate on the untouched test fold at a 0.50 threshold. Report accuracy, precision, recall, F1, ROC-AUC, and a confusion matrix.

The pipeline prevents test-set information from being used to estimate imputation values, outlier bounds, scaling parameters, or category encoding.

## Holdout performance

| Metric | Test score |
|---|---:|
| Accuracy | 0.7025 |
| Precision | 0.7254 |
| Recall | 0.8704 |
| F1-score | 0.7913 |
| ROC-AUC | 0.7400 |

| Actual / predicted | No purchase | Purchase |
|---|---:|---:|
| No purchase | 277 | 427 |
| Purchase | 168 | 1,128 |

The high recall can help a team build a broad prospect list. However, 427 of 704 non-purchasers are incorrectly flagged at this threshold, so a campaign based on every positive prediction would spend effort on many people who do not convert. Tune the decision threshold against campaign capacity and the relative cost of false positives and missed buyers.

Train accuracy is 0.7016 and train ROC-AUC is 0.7310, close to the test results. This single random split does not prove future performance; time-based validation and ongoing monitoring are appropriate before deployment.

## Customer patterns and model drivers

Descriptive purchase rates vary across the observed data. Premium members convert at 72.1% versus 66.1% for Regular and 61.0% for New members. Email traffic converts at 70.1%, while the other observed sources range from 63.0% to 65.1%. Tablet and desktop conversion is 67.1% and 66.7%, compared with 63.6% on mobile. These rates are descriptive and do not control for other customer differences.

In the fitted Logistic Regression, the largest positive coefficients include `Cart_Items` (+0.577), Premium membership (+0.541), and `Cart_Value_INR` (+0.411). Session duration (+0.273), pages viewed (+0.261), products viewed (+0.256), and previous orders (+0.216) also have positive coefficients. Mobile device (-0.219) and longer time since last visit (-0.214) have negative coefficients. Numeric coefficients are per one standard deviation; category coefficients are relative to the dropped one-hot baseline. These are model associations, not causal effects.

## Sales conversion recommendations

- Prioritize testing cart reminder and checkout assistance for high-probability sessions, while tracking incremental conversion against a holdout group.
- Use predicted probabilities to rank outreach and set a threshold based on campaign budget, incentive cost, and the cost of missing a buyer.
- Review mobile checkout friction because mobile sessions have a lower observed purchase rate and a negative model coefficient relative to the baseline device.
- Compare traffic sources on cost per incremental purchase, not conversion rate alone. Email has the strongest observed rate here, but channel economics are not in this dataset.
- Treat Premium membership as a useful segmentation signal and validate whether loyalty benefits improve outcomes before expanding offers.

## Limitations

- ROC-AUC 0.74 indicates moderate ranking ability, not certainty for individual predictions.
- The dataset has no timestamps, so the holdout cannot simulate future periods or detect drift.
- At-session cart and browsing variables are predictive, but can create operational leakage if they are not captured before the desired intervention.
- Default threshold 0.50 is a baseline and has not been optimized for campaign economics.
- A single dataset and model family are used; results may not generalize to other stores or time periods.

## Reproducibility and files

Run `python purchase_prediction.py` from the project directory after installing `requirements.txt`. The script regenerates EDA artifacts, the model, test metrics, confusion matrix, ROC plot, coefficients, and customer scores in `outputs/`. See `README.md` for command-line options and an inference example.

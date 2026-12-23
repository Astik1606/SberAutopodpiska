# Model card: Website Conversion Prediction

## Intended use

Educational and portfolio use for estimating the probability of a defined target action during a
website visit. The service is not intended to make automated decisions about people or to claim
causal marketing effects.

## Data and target

The training notebook uses 1,860,042 website sessions. A target action occurred in 50,314 sessions
(2.70%). Source data is not distributed with this repository.

## Model and evaluation

The selected pipeline uses scikit-learn preprocessing and XGBoost. Logistic regression, random
forest, and XGBoost were compared on a stratified 80/20 hold-out split. The executed notebook
reports test ROC-AUC 0.7123 for XGBoost. The selected pipeline was subsequently refitted on all
available data for the saved artifact.

## Limitations

- The random hold-out split does not estimate performance on future traffic periods.
- ROC-AUC measures ranking, not probability calibration or business value.
- The 0.5 decision threshold is illustrative and is not optimized for business costs.
- Associations with marketing channels do not prove that a channel caused a conversion.
- Drift monitoring, subgroup analysis, and out-of-time backtesting are not implemented.

## Operational requirements

Before real-world use, validate the target definition, perform out-of-time evaluation, calibrate
probabilities, select thresholds using explicit costs, and monitor data and performance drift.
Only load the serialized model from a trusted source.

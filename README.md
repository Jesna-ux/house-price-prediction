# House Price Prediction — Ames Housing Dataset

A machine learning project that predicts residential house sale prices,
built around the [Kaggle "House Prices: Advanced Regression
Techniques"](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
dataset. Covers the full pipeline — data cleaning, EDA, feature
engineering, model comparison, and evaluation — plus a deployable Flask
web app on top.

**[See the full report](./House_Price_Prediction_Report.docx)** for
detailed methodology, charts, and analysis.

## Results

Five regression models were trained and compared using 5-fold cross-validation:

| Model              | RMSE (log) | CV RMSE (log) | MAE (log) | R² Score | RMSE ($) |
|--------------------|:----------:|:-------------:|:---------:|:--------:|:--------:|
| **Gradient Boosting** | 0.1395   | **0.1328**     | 0.0913    | 0.8957   | 29,645   |
| Linear Regression   | 0.1393     | 0.1461         | 0.0867    | 0.8960   | 24,222   |
| Ridge Regression    | 0.1467     | 0.1430         | 0.0903    | 0.8846   | 25,682   |
| Lasso Regression    | 0.1472     | 0.1393         | 0.0895    | 0.8839   | 25,857   |
| Random Forest       | 0.1483     | 0.1437         | 0.0979    | 0.8821   | 30,764   |

**Gradient Boosting** was selected as the final model — it has the
lowest and most stable cross-validated RMSE, even though Linear
Regression showed a marginally higher single-split R².

The two strongest price drivers, confirmed by both correlation
analysis and feature importance, are **total square footage** and
**overall quality rating**.

See `plots/` for the full set of EDA and evaluation charts (target
distribution, correlation heatmap, missing-data breakdown, model
comparison, feature importance, and actual-vs-predicted).

## Web App

The final model is deployed as **Appraisal Desk AI**, a Flask app that
takes property details through a form and returns an instant price
estimate.

<table>
<tr>
<td><img src="./screenshots/form.jpeg" width="400"/></td>
<td><img src="./screenshots/result.jpeg" width="400"/></td>
</tr>
<tr>
<td align="center"><em>Input form</em></td>
<td align="center"><em>Prediction result</em></td>
</tr>
</table>

### How it fits together

The training script trains a Gradient Boosting model on ~200+ one-hot
encoded / engineered columns. A web form can't reasonably ask a user
for 200 inputs, so the app:

1. Asks for the **~18 features that actually drive the price** (size,
   quality, year built, neighborhood, baths, garage, etc.)
2. Fills in every *other* column with the **median/mode learned from
   the training data** (via `defaults.pkl`)
3. Recomputes the same engineered features the training script creates
   (`TotalSF`, `HouseAge`, `TotalBathrooms`, etc.)
4. Applies the same `log1p` transform to the same skewed columns
   (via `skewed_features.pkl`)
5. One-hot encodes and aligns to the exact column order the model
   was trained on (`feature_columns.pkl`)
6. Predicts on the log scale, then converts back to dollars

## Setup

### Step 1 — Generate the model artifacts

Download `train.csv` and `test.csv` from the
[Kaggle competition page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)
and place them in the project root, then run:

```bash
pip install -r requirements.txt
python house_price_analysis.py
```

This produces, all in the project root:

- `model.pkl`
- `feature_columns.pkl`
- `defaults.pkl`
- `skewed_features.pkl`

along with the full set of EDA/evaluation plots in `plots/`.

### Step 2 — Run the web app

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

## Project structure

```
.
├── app.py                   # Flask backend + inference logic
├── house_price_analysis.py  # data cleaning, EDA, training, evaluation
├── requirements.txt
├── model.pkl
├── feature_columns.pkl
├── defaults.pkl
├── skewed_features.pkl
├── templates/
│   ├── index.html            # input form
│   └── result.html           # prediction result
├── static/
│   └── style.css
├── plots/                    # EDA + evaluation charts, model_comparison.csv
└── screenshots/               # web app screenshots for this README
```

## Notes / honest limitations

- The form covers the most influential ~18 features (per the feature
  importance chart). Everything else is filled with training-set
  medians/modes rather than asked from the user — worth stating
  explicitly in a project writeup so it doesn't look accidental.
- The training pipeline's preprocessing logic (feature engineering,
  skew handling, encoding) is currently reproduced in a second place
  (`app.py`). In a production system, a single `sklearn.Pipeline`
  bundling preprocessing + model would be a cleaner single source of
  truth — a good "future work" item.
- No authentication, rate limiting, or logging — fine for a demo/local
  app, but worth flagging before any public deployment.

## Tools used

Python · pandas · numpy · scikit-learn · matplotlib · seaborn · scipy · Flask · joblib

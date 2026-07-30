import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, redirect, render_template, request, session, url_for

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "house-price-estimator-dev-key")

MODEL_PATH = "model.pkl"
FEATURE_COLUMNS_PATH = "feature_columns.pkl"
DEFAULTS_PATH = "defaults.pkl"
SKEWED_PATH = "skewed_features.pkl"

model = None
feature_columns = None
defaults = None
skewed_features = None
load_error = None

try:
    if all(os.path.exists(p) for p in [MODEL_PATH, FEATURE_COLUMNS_PATH, DEFAULTS_PATH, SKEWED_PATH]):
        model = joblib.load(MODEL_PATH)
        feature_columns = joblib.load(FEATURE_COLUMNS_PATH)
        defaults = joblib.load(DEFAULTS_PATH)
        skewed_features = joblib.load(SKEWED_PATH)
    else:
        missing = [p for p in [MODEL_PATH, FEATURE_COLUMNS_PATH, DEFAULTS_PATH, SKEWED_PATH] if not os.path.exists(p)]
        load_error = f"Missing required file(s): {', '.join(missing)}. See README.md."
except Exception as e:
    load_error = f"Error loading model artifacts: {e}"

.
NEIGHBORHOODS = [
    "NAmes", "CollgCr", "OldTown", "Edwards", "Somerst", "Gilbert",
    "NridgHt", "Sawyer", "NWAmes", "SawyerW", "BrkSide", "Crawfor",
    "Mitchel", "NoRidge", "Timber", "IDOTRR", "ClearCr", "StoneBr",
    "SWISU", "MeadowV", "Blmngtn", "BrDale", "Veenker", "NPkVill", "Blueste"
]


def build_feature_row(form):
    """Take form inputs, rebuild a single row matching the training pipeline."""

    row = defaults.copy()

    row["OverallQual"] = int(form["OverallQual"])
    row["OverallCond"] = int(form["OverallCond"])
    row["GrLivArea"] = float(form["GrLivArea"])
    row["TotalBsmtSF"] = float(form["TotalBsmtSF"])
    row["1stFlrSF"] = float(form["FirstFlrSF"])
    row["2ndFlrSF"] = float(form["SecondFlrSF"])
    row["GarageCars"] = int(form["GarageCars"])
    row["GarageArea"] = float(form["GarageArea"])
    row["YearBuilt"] = int(form["YearBuilt"])
    row["YearRemodAdd"] = int(form["YearRemodAdd"])
    row["FullBath"] = int(form["FullBath"])
    row["HalfBath"] = int(form["HalfBath"])
    row["BsmtFullBath"] = int(form["BsmtFullBath"])
    row["BsmtHalfBath"] = int(form["BsmtHalfBath"])
    row["TotRmsAbvGrd"] = int(form["TotRmsAbvGrd"])
    row["Fireplaces"] = int(form["Fireplaces"])
    row["LotArea"] = float(form["LotArea"])
    row["Neighborhood"] = form["Neighborhood"]
    row["YrSold"] = int(form.get("YrSold", 2010))

    df = pd.DataFrame([row])

    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
    df["TotalBathrooms"] = (df["FullBath"] + 0.5 * df["HalfBath"] +
                             df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"])
    df["TotalPorchSF"] = (df["OpenPorchSF"] + df["EnclosedPorch"] +
                           df["3SsnPorch"] + df["ScreenPorch"])
    df["HasPool"] = (df["PoolArea"] > 0).astype(int)
    df["Has2ndFloor"] = (df["2ndFlrSF"] > 0).astype(int)
    df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
    df["HasBasement"] = (df["TotalBsmtSF"] > 0).astype(int)
    df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
    df["IsRemodeled"] = (df["YearBuilt"] != df["YearRemodAdd"]).astype(int)

    for feat in skewed_features:
        if feat in df.columns:
            df[feat] = np.log1p(df[feat].clip(lower=0))

    df = pd.get_dummies(df, drop_first=True)
    df = df.reindex(columns=feature_columns, fill_value=0)

    return df


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", neighborhoods=NEIGHBORHOODS, load_error=load_error)


def _store_result(price=None, error=None):
    session["prediction_result"] = {"price": price, "error": error}


@app.route("/predict", methods=["GET"])
def predict_get():
    return redirect(url_for("index"))


@app.route("/predict", methods=["POST"])
def predict():
    if load_error:
        _store_result(error=load_error)
        return redirect(url_for("result"))

    try:
        X_row = build_feature_row(request.form)
        pred_log = model.predict(X_row)[0]
        pred_price = float(np.expm1(pred_log))
        _store_result(price=f"{pred_price:,.0f}")
    except Exception as e:
        _store_result(error=f"Prediction failed: {e}")

    return redirect(url_for("result"))


@app.route("/result", methods=["GET"])
def result():
    result_data = session.pop("prediction_result", None)
    if not result_data:
        return redirect(url_for("index"))
    return render_template(
        "result.html",
        price=result_data.get("price"),
        error=result_data.get("error"),
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)

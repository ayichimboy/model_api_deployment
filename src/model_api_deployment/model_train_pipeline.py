"""Pipeline for timeseries model build"""

import pandas as pd
import datetime as dt

from pathlib import Path

from model_api_deployment.get_clean_data import (
    transform_error_check,
    split_timeindex,
)
from model_api_deployment.get_features import create_features, simple_features
from model_api_deployment.get_models import model_configuration, model_metrics

import joblib

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s | %(levelname)s",
    datefmt="%Y%m%d-%H%M%S",
)
logger = logging.getLogger(__name__)

logger.info("Update")
logger.warning("Something Could Break")
logger.error("Something Broke")
logger.debug("Debug something")


def main():
    ROOT_DIR = Path(__file__).resolve().parents[2]
    DATA_DIR = ROOT_DIR / "data_src"

    data_path = DATA_DIR / "temperature_data.csv"
    if not data_path.is_file():
        raise FileNotFoundError(data_path)

    df = pd.read_csv(data_path)
    logger.info("Data Frame Successfully Loaded: %s", df.shape)
    if df.empty:
        raise ValueError(f"Loaded DataFrame is Empty: {df.shape}")
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Loaded Data Not Dataframe:{type(df)}")

    dfn = transform_error_check(df)
    logger.info("Data Successfully Transformed and Error Checked: %s", dfn.shape)

    df_features = simple_features(dfn)
    logger.info("Model Features Successfully Created: %s", df_features.shape)

    X_train, X_test, y_train, y_test = split_timeindex(df_features)
    logger.info(
        f"Train Test Split Completed Successfully:\n"
        f"Shape of X-Train: {X_train.shape}\n"
        f"Shape of X-Test: {X_test.shape}\n"
        f"Shape of y_train: {y_train.shape}\n"
        f"Shape of y_test: {y_test.shape}"
    )
    search = model_configuration()
    model_name = type(search.estimator[-1]).__name__
    logger.info("Training model %s", model_name)

    search.fit(X_train, y_train)
    logger.info(
        "Completed training %s with CV MAE: %.4f",
        model_name,
        -search.best_score_,
    )

    models_dir = ROOT_DIR / "models_dir"
    models_dir.mkdir(parents=True, exist_ok=True)
    today = dt.datetime.today().strftime("%Y%m%d-%H%M%S")

    joblib.dump(
        search.best_estimator_, models_dir / f"best_search_model_{today}.joblib"
    )
    joblib.dump(search, models_dir / f"search_model_{today}.joblib")
    logger.info("Model Successfully Saved to models folder: %s", models_dir)

    results = model_metrics(y_test, X_test, search)
    final_results = pd.DataFrame([results])
    results_dir = ROOT_DIR / "results_dir"
    results_dir.mkdir(parents=True, exist_ok=True)
    final_results.to_csv(results_dir / f"model_metrics_{today}.csv", index=False)
    logger.info("Model Metrics Saved to: %s", results_dir)


if __name__ == "__main__":
    main()

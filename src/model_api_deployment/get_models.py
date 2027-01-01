import pandas as pd
import numpy as np
import datetime as dt

from sklearn.model_selection import (
    RandomizedSearchCV,
    TimeSeriesSplit,
)

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from xgboost import XGBRegressor

from scipy.stats import randint, uniform, loguniform

import logging
logger = logging.getLogger(__name__)


def model_configuration(    
    random_state:int = 42,
    test_size:float = 0.2,
    n_iter:int = 10,
    n_splits:int = 5,
    ):
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "xgb_model",
                XGBRegressor(
                    objective="reg:squarederror",
                    random_state=random_state,
                    tree_method = "hist",
                    n_jobs=1,
                ),
            ),
        ]
    )

    params = {
        "xgb_model__learning_rate": loguniform(0.01, 0.05),
        "xgb_model__max_depth": randint(2, 11),
        "xgb_model__n_estimators": randint(100, 300),
        "xgb_model__min_child_weight": randint(1, 11),
        "xgb_model__subsample": uniform(0.6, 0.4),
        "xgb_model__reg_alpha": loguniform(1e-4, 10),
        "xgb_model__reg_lambda": loguniform(1e-3, 100),
    }

    cv = TimeSeriesSplit(n_splits=n_splits)

    search = RandomizedSearchCV(
        param_distributions=params,
        estimator=model,
        n_iter=n_iter,
        random_state=random_state,
        cv=cv,
        scoring="neg_mean_absolute_error",
        refit=True,
        return_train_score=True,
        error_score="raise",
    )

    return search


def model_metrics(
    y_test:pd.Series, 
    X_test:pd.DataFrame,
    model:RandomizedSearchCV)-> pd.DataFrame:
    model_features = model.feature_names_in_
    missing = [col for col in model_features if col not in X_test.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if y_test.hasnans:
        raise ValueError("NAs present in data")
    y_predict = model.predict(X_test)
    
    y_test = np.array(y_test)
    y_predict = np.array(y_predict)
    
    mae = mean_absolute_error(y_test, y_predict)
    mse = mean_squared_error(y_test, y_predict)
    r2score = r2_score(y_test, y_predict)
    
    results = {}
    results["MAE"] = round(mae, 3)
    results["MSE"] = round(mse, 3)
    results["R2"] = round(r2score, 3)
    
    return results
    
"""Create features for model development"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    features = {}
    variables = {"rh": "relative_humidity", "dw": "dew_point"}

    lags = [2, 3, 6]
    windows = [2, 4, 6]

    idx = df.index

    hours = idx.hour + idx.minute / 60 + idx.second / 3600

    features["total_hours"] = hours
    features["day_of_month"] = idx.day
    features["day_of_year"] = idx.dayofyear
    features["month"] = idx.month
    features["year"] = idx.year

    hour_angle = np.pi * 2 * hours / 24
    features["sin_hour"] = np.sin(hour_angle)
    features["cos_hour"] = np.cos(hour_angle)

    features["is_day"] = ((hours >= 7) & (hours < 17)).astype(int)

    for name, col in variables.items():
        series = df[col]

        for lag in lags:
            features[f"{name}_lag_{lag}"] = series.shift(lag)

        for window in windows:
            rolling = series.rolling(window)

            features[f"{name}_mean_{window}"] = rolling.mean()
            features[f"{name}_std_{window}"] = rolling.std()
            features[f"{name}_min_{window}"] = rolling.min()
            features[f"{name}_max_{window}"] = rolling.max()

    rh = df["relative_humidity"]
    dw = df["dew_point"]

    features["rh_dw_interaction"] = rh * dw
    final_results = pd.concat([df, pd.DataFrame(features, index=df.index)], axis=1)
    logger.info(f"Feature Creation Complete: {final_results.shape}")
    return final_results


def simple_features(df: pd.DataFrame) -> pd.DataFrame:
    final_results = df.copy()
    logger.info(f"Feature Creation Complete: {final_results.shape}")
    return final_results

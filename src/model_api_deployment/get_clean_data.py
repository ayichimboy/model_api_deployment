import pandas as pd
import numpy as np


def transform_error_check(
    df: pd.DataFrame,
    new_cols: list = ["timestamp", "temperature", "relative_humidity", "dew_point"],
) -> pd.DataFrame:
    dfn = df.copy()
    dfn = (
        df.iloc[:, 1:5]
        .set_axis(new_cols, axis="columns")
        .dropna()
        .reset_index(drop=True)
    )
    dfn["timestamp"] = pd.to_datetime(dfn["timestamp"], errors="coerce")
    dfn = dfn.set_index("timestamp").sort_index(ascending=True)
    dfn = dfn.dropna()

    if not isinstance(dfn.index, pd.DatetimeIndex):
        raise TypeError("Wrong Index file type")
    if not dfn.index.is_monotonic_increasing:
        raise ValueError("Index is not ordered")
    if dfn.index.hasnans:
        raise ValueError("Index has NA values")

    rh = dfn["relative_humidity"]
    if not rh.between(0, 100, inclusive="right").all():
        raise ValueError("Relative Humidity must be Percent")
    return dfn


def split_timeindex(df: pd.DataFrame, target: str = "temperature"):
    X = df.drop(target, axis=1)
    y = df[target]

    dates = df.index.normalize().unique()
    train_size = 0.8
    split = int(len(dates) * train_size)
    split_date = dates[split]

    X_train = X.loc[X.index < split_date]
    X_test = X.loc[X.index >= split_date]
    y_train = y.loc[y.index < split_date]
    y_test = y.loc[y.index >= split_date]

    return X_train, X_test, y_train, y_test

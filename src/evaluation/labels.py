import pandas as pd
def kev_label_asof(df: pd.DataFrame, asof: str | pd.Timestamp) -> pd.Series:

    boundary = pd.Timestamp(asof, tz="UTC") if not isinstance(asof, pd.Timestamp) else asof
    added = pd.to_datetime(df["kev_date_added"], format="ISO8601", utc=True, errors="coerce")
    unparsed = added.isna() & df["kev_date_added"].notna()
    if unparsed.any():
        raise ValueError(f"{int(unparsed.sum())} kev_date_added values failed to parse")
    return (added < boundary).astype(int)
def temporal_labels(
    train: pd.DataFrame, test: pd.DataFrame, split_date: str, mode: str = "asof_split"
) -> tuple[pd.Series, pd.Series]:

    if mode == "asof_split":
        y_train = kev_label_asof(train, split_date)
    elif mode == "today":
        y_train = train["in_kev"].astype(int)
    else:
        raise ValueError(f"unknown label mode {mode!r}; use 'asof_split' or 'today'")
    return y_train, test["in_kev"].astype(int)

import logging
import re

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def _split_to_list(x):
    if pd.isna(x):
        return []
    parts = re.split(r"[,;]", x)
    out = []
    for addr in parts:
        addr = addr.strip()
        if addr:
            out.append(addr)
    return out


def _strip_non_ascii(x):
    if isinstance(x, str):
        return re.sub(r"[^\x20-\x7E]", "", x)
    return x


def chat_normalization(df):
    df.columns = df.columns.str.strip().str.lower().str.replace(r"\s+", "_", regex=True)

    df.dropna(how="all", inplace=True)
    df.drop_duplicates(inplace=True)
    if "from" in df.columns:
        df["from"] = (
            df["from"]
            .astype(str)
            .str.strip()
            .str.lower()
            .replace("nan", np.nan)
        )

    if "to" in df.columns:
        df["to"] = (
            df["to"]
            .astype(str)
            .str.strip()
            .str.lower()
            .replace("nan", np.nan)
        )
        df["to_list"] = df["to"].apply(_split_to_list)
        df["recipient_count"] = df["to_list"].apply(len)

    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)
        invalid_time = df["time"].isna().sum()
        if invalid_time > 0:
            log.warning("%s rows dropped due to unparseable timestamps", invalid_time)
        df.dropna(subset=["time"], inplace=True)
        df["date"] = df["time"].dt.date
        df["hour"] = df["time"].dt.hour
        df["day_of_week"] = df["time"].dt.day_name()
        df["week"] = df["time"].dt.isocalendar().week.astype(int)
        df["month"] = df["time"].dt.month
        df["year"] = df["time"].dt.year
        df["is_weekend"] = df["time"].dt.dayofweek >= 5

    if "body" in df.columns:
        df["body"] = (
            df["body"]
            .astype(str)
            .str.strip()
            .replace("nan", np.nan)
        )

        df["body"] = df["body"].str.replace(r"<[^>]+>", " ", regex=True)
        df["body"] = df["body"].str.replace(r"\s+", " ", regex=True).str.strip()
        df["body"] = df["body"].apply(_strip_non_ascii)
        df["body_length"] = df["body"].str.len()
        df["word_count"] = df["body"].str.split().str.len()
        df["is_empty_body"] = df["body"].isna() | (df["body"].str.strip() == "")

    critical_cols = ["from", "to", "body"]
    for col in critical_cols:
        if col in df.columns:
            null_count = df[col].isna().sum()
            if null_count > 0:
                log.info("Column '%s' has %s missing values", col, null_count)

    if "time" in df.columns:
        df.sort_values("time", inplace=True)

    df.reset_index(drop=True, inplace=True)

    return df

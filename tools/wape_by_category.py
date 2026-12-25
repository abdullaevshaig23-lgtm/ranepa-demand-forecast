"""CSV со спросом и WAPE двух прогнозов по товарным категориям."""

import argparse
import sys
from pathlib import Path

import pandas as pd


def wape_by_category(predictions_file, products_file):
    predictions = pd.read_csv(
        predictions_file, usecols=["pr_sku_id", "actual", "baseline", "boosting"],
        dtype={"pr_sku_id": "string"},
    )
    products = pd.read_csv(
        products_file, usecols=["pr_sku_id", "pr_cat_id"], dtype="string",
    )
    rows = predictions.merge(products, how="left", on="pr_sku_id", validate="m:1")
    if rows["pr_cat_id"].isna().any():
        raise ValueError("В справочнике отсутствует категория для одного или нескольких товаров")
    rows["ae_baseline"] = (rows["actual"] - rows["baseline"]).abs()
    rows["ae_boosting"] = (rows["actual"] - rows["boosting"]).abs()
    totals = rows.groupby("pr_cat_id", as_index=False).agg(
        demand=("actual", "sum"),
        ae_baseline=("ae_baseline", "sum"),
        ae_boosting=("ae_boosting", "sum"),
    )
    denominator = totals["demand"].replace(0, float("nan"))
    totals["wape_baseline"] = totals["ae_baseline"] / denominator
    totals["wape_boosting"] = totals["ae_boosting"] / denominator
    return totals[["pr_cat_id", "demand", "wape_baseline", "wape_boosting"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("rerun/test_predictions.csv.gz"))
    parser.add_argument("--products", type=Path, default=Path("data/pr_df.csv"))
    args = parser.parse_args()
    try:
        report = wape_by_category(args.predictions, args.products)
        if report.empty:
            raise ValueError("Нет прогнозов для группировки")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    report.to_csv(sys.stdout, index=False, lineterminator="\n")

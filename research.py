"""One-day sales forecast and paired inventory simulation for the Lenta hackathon data."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

SOURCE_HASHES = {
    "sales_df_train.csv": "2e34b14915d0f3ae98f4b9c5803d754f76afd7d8",
    "pr_df.csv": "28150914435c6d0aaacda29f497d12344baca1dd",
    "st_df.csv": "d950c6bb542d592627c75a8c57e7c449f22479c4",
}
KEY = ["st_id", "pr_sku_id"]
WINDOW = 56
TEST_WEEKS = 8
VALIDATION_WEEKS = 4
MAIN_SAFETY_QUANTILE = 0.80
RANDOM_STATE = 25


def git_blob_hash(path):
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def wape(actual, prediction):
    return float(np.abs(actual - prediction).sum() / np.abs(actual).sum())


def prepare(data_dir):
    for filename, expected_hash in SOURCE_HASHES.items():
        path = data_dir / filename
        if git_blob_hash(path) != expected_hash:
            raise ValueError(f"Unexpected source version: {path}")

    sales = pd.read_csv(data_dir / "sales_df_train.csv", parse_dates=["date"])
    products = pd.read_csv(data_dir / "pr_df.csv")
    stores = pd.read_csv(data_dir / "st_df.csv")
    assert set(sales.st_id).issubset(stores.st_id)
    promo = sales.pr_sales_type_id.eq(1)
    assert sales.loc[promo, "pr_sales_in_units"].equals(
        sales.loc[promo, "pr_promo_sales_in_units"].rename("pr_sales_in_units")
    )
    assert sales.loc[~promo, "pr_promo_sales_in_units"].eq(0).all()

    latest = sales.date.max()
    last_sunday = latest - pd.Timedelta(days=(latest.dayofweek + 1) % 7)
    test_start = last_sunday - pd.Timedelta(days=7 * TEST_WEEKS - 1)
    val_start = test_start - pd.Timedelta(weeks=VALIDATION_WEEKS)
    # The sample is fixed before the validation and test periods.
    selection_start = val_start - pd.Timedelta(days=WINDOW)

    daily = (
        sales.groupby(KEY + ["date"], as_index=False, sort=False).pr_sales_in_units
        .sum()
        .rename(columns={"pr_sales_in_units": "actual"})
    )
    negative_days = int(daily.actual.lt(0).sum())
    daily["actual"] = daily.actual.clip(lower=0).astype("int32")
    recent = daily[daily.date.between(selection_start, val_start - pd.Timedelta(days=1))]
    qualifying_stores = recent[recent.actual.gt(0)].groupby("st_id").date.nunique()
    qualifying_stores = qualifying_stores[qualifying_stores.ge(42)].index
    recent_positive = recent[recent.actual.gt(0) & recent.st_id.isin(qualifying_stores)]
    recent_positive = recent_positive.merge(products[["pr_sku_id", "pr_uom_id"]], on="pr_sku_id", validate="m:1")
    unit = int(recent_positive.groupby("pr_uom_id").size().idxmax())
    eligible = (
        recent_positive[recent_positive.pr_uom_id.eq(unit)].groupby(KEY).date.nunique()
        .loc[lambda days: days.ge(28)]
        .rename("positive_days_pre_validation")
        .reset_index()
    )
    observed = daily.merge(eligible[KEY], on=KEY, validate="m:1")
    dates = pd.DataFrame({"date": pd.date_range(sales.date.min(), last_sunday)})
    panel = eligible.merge(dates, how="cross").merge(observed, on=KEY + ["date"], how="left", validate="1:1")
    panel = panel.merge(products[["pr_sku_id", "pr_cat_id"]], on="pr_sku_id", validate="m:1")
    panel = panel.sort_values(KEY + ["date"], ignore_index=True)
    panel["source_row"] = panel.actual.notna()
    panel["actual"] = panel.actual.fillna(0).astype("int32")
    panel["day_of_week"] = panel.date.dt.dayofweek
    panel["day_of_month"] = panel.date.dt.day
    panel["month"] = panel.date.dt.month
    for categorical in ["st_id", "pr_cat_id"]:
        panel[categorical + "_feature"] = panel[categorical].astype("category")

    group = panel.groupby(KEY, sort=False).actual
    for day in (1, 2, 3, 7, 14, 21, 28):
        panel[f"lag_{day}"] = group.shift(day).astype("float32")
    for day in (7, 14, 28):
        trailing = group.transform(lambda series: series.shift(1).rolling(day, min_periods=day).mean())
        panel[f"mean_{day}"] = trailing.astype("float32")
    features = ["st_id_feature", "pr_cat_id_feature", "day_of_week", "day_of_month", "month"]
    features += [col for col in panel if col.startswith(("lag_", "mean_"))]
    first_record = observed.groupby(KEY, as_index=False).date.min().rename(columns={"date": "first_record"})
    panel = panel.merge(first_record, on=KEY, validate="m:1")
    panel = panel[panel.date.ge(panel.first_record + pd.Timedelta(days=28)) & panel.lag_28.notna()].copy()
    raw = {
        "rows": len(sales), "stores": sales.st_id.nunique(), "products": sales.pr_sku_id.nunique(),
        "start": str(sales.date.min().date()), "end": str(latest.date()),
        "negative_source_rows": int(sales.pr_sales_in_units.lt(0).sum()),
        "negative_daily_totals": negative_days, "unit_code": unit,
        "eligible_stores": eligible.st_id.nunique(), "eligible_products": eligible.pr_sku_id.nunique(),
        "eligible_pairs": len(eligible), "selection_start": str(selection_start.date()),
        "selection_end": str((val_start - pd.Timedelta(days=1)).date()),
        "validation_start": str(val_start.date()),
        "validation_end": str((test_start - pd.Timedelta(days=1)).date()),
        "test_start": str(test_start.date()), "test_end": str(last_sunday.date()),
    }
    return panel, eligible, features, raw, val_start, test_start


def model(loss, leaves):
    return HistGradientBoostingRegressor(
        loss=loss, max_iter=160, learning_rate=0.075, max_leaf_nodes=leaves,
        min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=RANDOM_STATE,
    )


def simulate(frame, forecast, safety):
    actual = frame.actual.to_numpy().reshape(-1, WINDOW)
    estimates = np.ceil(np.maximum(frame[forecast].to_numpy().reshape(-1, WINDOW), 0)).astype("int32")
    stock = safety.to_numpy().astype("int32").copy()
    endings = np.zeros_like(estimates)
    unmet = np.zeros_like(estimates)
    receipts = np.zeros_like(estimates)

    for day in range(WINDOW):
        target = estimates[:, day] + safety.to_numpy()
        order = np.maximum(0, target - stock)
        available = stock + order
        sold = np.minimum(available, actual[:, day])
        stock = available - sold
        endings[:, day] = stock
        unmet[:, day] = actual[:, day] - sold
        receipts[:, day] = order
        assert np.all(stock >= 0) and np.all(unmet[:, day] >= 0)

    result = {
        "mean_end_stock": float(endings.mean()), "unmet_share": float(unmet.sum() / actual.sum()),
        "unmet_units": int(unmet.sum()), "total_orders": int(receipts.sum()),
    }
    return result, endings.ravel(), unmet.ravel(), receipts.ravel()


def run(data_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    panel, eligible, features, summary, val_start, test_start = prepare(data_dir)
    train = panel[panel.date < val_start]
    validation = panel[panel.date.between(val_start, test_start - pd.Timedelta(days=1))].copy()
    test = panel[panel.date >= test_start].sort_values(KEY + ["date"]).copy()
    summary.update({
        "training_rows": len(train), "validation_rows": len(validation), "test_rows": len(test),
        "test_observed_rows": int(test.source_row.sum()), "test_missing_rows": int((~test.source_row).sum()),
        "test_observed_zero_rows": int((test.source_row & test.actual.eq(0)).sum()),
        "test_demand": int(test.actual.sum()), "train_start": str(train.date.min().date()),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    })
    assert all(test.groupby(KEY).size().eq(WINDOW))
    assert len(test) == len(eligible) * WINDOW
    assert (train.date.max() < validation.date.min() < test.date.min())

    candidates = []
    with threadpool_limits(limits=4):
        for loss, leaves in [("squared_error", 31), ("poisson", 31), ("absolute_error", 31)]:
            fitted = model(loss, leaves).fit(train[features], train.actual)
            score = wape(validation.actual, np.maximum(0, fitted.predict(validation[features])))
            candidates.append({"loss": loss, "leaves": leaves, "wape": score})
        winner = min(candidates, key=lambda row: row["wape"])
        development = panel[panel.date < test_start]
        fitted = model(winner["loss"], winner["leaves"]).fit(development[features], development.actual)
        test["boosting"] = np.maximum(0, fitted.predict(test[features]))
    test["baseline"] = test.lag_7
    summary["validation_baseline"] = wape(validation.actual, validation.lag_7)
    summary["validation_candidates"] = candidates
    summary["model"] = winner["loss"]
    summary["forecasts"] = {
        name: {"wape": wape(test.actual, test[name]),
               "mae": float((test.actual - test[name]).abs().mean()),
               "bias": float((test[name] - test.actual).sum() / test.actual.sum())}
        for name in ("baseline", "boosting")
    }
    validation["baseline_shortfall"] = (validation.actual - validation.lag_7).clip(lower=0)
    pairs = pd.MultiIndex.from_frame(test[KEY].drop_duplicates())
    inventory = []
    inventory_detail = test[KEY + ["date", "actual"]].copy()
    for quantile in (0.50, MAIN_SAFETY_QUANTILE, 0.95):
        safety = (
            validation.groupby(KEY).baseline_shortfall.quantile(quantile)
            .reindex(pairs).fillna(0).apply(np.ceil).astype("int32")
        )
        for name in ("baseline", "boosting"):
            metrics, endings, unmet, receipts = simulate(test, name, safety)
            metrics.update({"safety_quantile": quantile, "model": name, "mean_safety": float(safety.mean())})
            inventory.append(metrics)
            if quantile == MAIN_SAFETY_QUANTILE:
                for column, values in [("stock", endings), ("unmet", unmet), ("orders", receipts)]:
                    inventory_detail[f"{column}_{name}"] = values
                inventory_detail["safety"] = np.repeat(safety.to_numpy(), WINDOW)
    summary["inventory"] = inventory
    comparison = [
        {
            "model": scenario["model"],
            "wape": summary["forecasts"][scenario["model"]]["wape"],
            "mean_end_stock": scenario["mean_end_stock"],
            "unmet_share": scenario["unmet_share"],
            "safety_quantile": MAIN_SAFETY_QUANTILE,
        }
        for scenario in inventory
        if scenario["safety_quantile"] == MAIN_SAFETY_QUANTILE
    ]
    diagnostics = []
    for (store, week), rows in test.groupby(["st_id", test.date.dt.to_period("W-SUN")], sort=True):
        record = {"store": store, "week_start": str(week.start_time.date()), "rows": len(rows),
                  "demand": int(rows.actual.sum()), "observed_rows": int(rows.source_row.sum())}
        for name in ("baseline", "boosting"):
            record["ae_" + name] = float((rows.actual - rows[name]).abs().sum())
        diagnostics.append(record)
    by_week = pd.DataFrame(diagnostics).groupby("week_start", as_index=False).sum(numeric_only=True)
    by_store = pd.DataFrame(diagnostics).groupby("store", as_index=False).sum(numeric_only=True)
    by_store["pairs"] = eligible.groupby("st_id").size().reindex(by_store.store).to_numpy()
    for report in (by_week, by_store):
        for name in ("baseline", "boosting"):
            report["wape_" + name] = report["ae_" + name] / report.demand.replace(0, np.nan)
    summary["weeks_won"] = int(by_week.wape_boosting.lt(by_week.wape_baseline).sum())
    summary["stores_won"] = int(by_store.wape_boosting.lt(by_store.wape_baseline).sum())
    summary["sensitivity_observed_only"] = {
        name: wape(test.loc[test.source_row, "actual"], test.loc[test.source_row, name])
        for name in ("baseline", "boosting")
    }

    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    eligible.to_csv(output_dir / "sample.csv", index=False)
    by_week.to_csv(output_dir / "forecast_by_week.csv", index=False)
    by_store.to_csv(output_dir / "forecast_by_store.csv", index=False)
    pd.DataFrame(inventory).to_csv(output_dir / "inventory_scenarios.csv", index=False)
    pd.DataFrame(comparison).to_csv(output_dir / "model_comparison.csv", index=False)
    test[KEY + ["date", "source_row", "actual", "baseline", "boosting"]].to_csv(
        output_dir / "test_predictions.csv.gz", compression={"method": "gzip", "mtime": 0}, index=False,
    )
    inventory_detail.to_csv(
        output_dir / "inventory_test.csv.gz", compression={"method": "gzip", "mtime": 0}, index=False,
    )
    joblib.dump({"model": fitted, "features": features}, output_dir / "boosting.joblib", compress=3)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("--data-dir", type=Path, required=True)
    arguments.add_argument("--output-dir", type=Path, required=True)
    args = arguments.parse_args()
    run(args.data_dir, args.output_dir)

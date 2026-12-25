"""Проверка структуры трех исходных CSV перед запуском расчета."""

import argparse
import csv
from datetime import date
from pathlib import Path


REQUIRED_COLUMNS = {
    "sales_df_train.csv": {
        "st_id", "pr_sku_id", "date", "pr_sales_type_id",
        "pr_sales_in_units", "pr_promo_sales_in_units",
    },
    "pr_df.csv": {"pr_sku_id", "pr_uom_id", "pr_cat_id"},
    "st_df.csv": {"st_id"},
}


def check_inputs(data_dir):
    for filename, required in REQUIRED_COLUMNS.items():
        path = data_dir / filename
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            missing = required.difference(rows.fieldnames or ())
            if missing:
                raise ValueError(f"{filename}: нет столбцов {', '.join(sorted(missing))}")
            if filename != "sales_df_train.csv":
                if next(rows, None) is None:
                    raise ValueError(f"{filename}: нет записей")
                continue

            count = 0
            first_day = last_day = None
            for row in rows:
                try:
                    day = date.fromisoformat(row["date"] or "")
                except ValueError as error:
                    raise ValueError(f"{filename}: неверная дата в строке {rows.line_num}") from error
                first_day = day if first_day is None else min(first_day, day)
                last_day = day if last_day is None else max(last_day, day)
                count += 1
            if count == 0:
                raise ValueError(f"{filename}: нет записей")

    return count, first_day, last_day


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    try:
        count, start, end = check_inputs(args.data_dir)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Строк продаж: {count:,}".replace(",", " "))
    print(f"Период: {start:%d.%m.%Y} - {end:%d.%m.%Y}")

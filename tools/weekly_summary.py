"""Таблица WAPE базового прогноза и бустинга по неделям теста."""

import argparse
from pathlib import Path

import pandas as pd


COLUMNS = ["week_start", "wape_baseline", "wape_boosting"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("rerun/forecast_by_week.csv"))
    args = parser.parse_args()
    try:
        weekly = pd.read_csv(args.input, usecols=COLUMNS)[COLUMNS].sort_values("week_start")
        if weekly.empty:
            raise ValueError("Нет недель для сравнения")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    display = weekly.rename(columns=dict(zip(COLUMNS, ["Неделя с", "База", "Бустинг"])))
    print(display.to_string(index=False, formatters={
        "База": "{:.2%}".format,
        "Бустинг": "{:.2%}".format,
    }, na_rep="-"))
    comparable = weekly.dropna(subset=COLUMNS[1:])
    wins = comparable["wape_boosting"].lt(comparable["wape_baseline"]).sum()
    print(f"Бустинг точнее базы в {wins} из {len(comparable)} недель с рассчитанной WAPE.")

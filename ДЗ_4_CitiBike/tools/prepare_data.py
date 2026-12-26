"""Необязательный скрипт: создаёт два небольших CSV из исходного Citi Bike.

Для обычного запуска Flask этот скрипт НЕ нужен: готовые CSV уже лежат в data/.

Запуск из корня проекта:
    python tools/prepare_data.py /полный/путь/citibike_202401_teaching_raw.csv

Исходный CSV открывается только для чтения и никогда не редактируется.
Скрипт оставляет поездки, начавшиеся в январе 2024 года, рассчитывает
длительность и сохраняет агрегаты по типу пользователя:
- data/citibike_hourly_member.csv — час суток × тип пользователя;
- data/citibike_daily_member.csv — дата × тип пользователя.

"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def prepare(raw_path: Path, output_dir: Path) -> None:
    required = ["ride_id", "started_at", "ended_at", "member_casual"]

    # Читаем только нужные столбцы: остальные поля поездок в агрегаты не попадают.
    trips = pd.read_csv(raw_path, usecols=required)
    trips["started_at"] = pd.to_datetime(trips["started_at"], errors="raise")
    trips["ended_at"] = pd.to_datetime(trips["ended_at"], errors="raise")

    if trips[required].isna().any().any():
        raise ValueError("В необходимых столбцах исходного CSV есть пропуски")

    unknown = set(trips["member_casual"].unique()).difference({"member", "casual"})
    if unknown:
        raise ValueError(f"Неожиданные категории member_casual: {sorted(unknown)}")

    # В файл с названием «202401» попало несколько поездок 31 декабря 2023 года.
    # Оставляем только начала поездок внутри календарного января 2024 года.
    january = trips[
        (trips["started_at"] >= "2024-01-01")
        & (trips["started_at"] < "2024-02-01")
    ].copy()
    if january.empty:
        raise ValueError("В исходном CSV нет поездок за январь 2024 года")

    january["duration_min"] = (
        january["ended_at"] - january["started_at"]
    ).dt.total_seconds() / 60
    if (january["duration_min"] <= 0).any():
        raise ValueError("Есть поездки с неположительной длительностью: проверьте исходник")

    january["start_hour"] = january["started_at"].dt.hour
    january["date"] = january["started_at"].dt.strftime("%Y-%m-%d")

    # Одна строка результата — один час и одна категория пользователей.
    hourly = (
        january.groupby(["start_hour", "member_casual"], as_index=False)
        .agg(
            trip_count=("ride_id", "size"),
            median_duration_min=("duration_min", "median"),
        )
        .sort_values(["start_hour", "member_casual"])
    )

    # Одна строка результата — одна дата и одна категория пользователей.
    daily = (
        january.groupby(["date", "member_casual"], as_index=False)
        .agg(
            trip_count=("ride_id", "size"),
            median_duration_min=("duration_min", "median"),
        )
        .sort_values(["date", "member_casual"])
    )

    # Округляем только сохраняемый результат, а не исходные поездки.
    hourly["median_duration_min"] = hourly["median_duration_min"].round(3)
    daily["median_duration_min"] = daily["median_duration_min"].round(3)

    output_dir.mkdir(parents=True, exist_ok=True)
    hourly_path = output_dir / "citibike_hourly_member.csv"
    daily_path = output_dir / "citibike_daily_member.csv"
    hourly.to_csv(hourly_path, index=False)
    daily.to_csv(daily_path, index=False)

    print(f"Исходный файл прочитан, но не изменён: {raw_path}")
    print(f"Поездок с началом в январе 2024 года: {len(january)}")
    print(f"{hourly_path}: {len(hourly)} строк")
    print(f"{daily_path}: {len(daily)} строк")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_csv", type=Path, help="Путь к исходному CSV Citi Bike")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    prepare(args.raw_csv.expanduser().resolve(), project_root / "data")

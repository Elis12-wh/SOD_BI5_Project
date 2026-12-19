"""
Воспроизводимая очистка данных о курсе доллара США.

Домашнее задание № 3.
Автор: Быкова Елизавета.

При разработке использовался ChatGPT.
Структура адаптирована из учебного примера Citi Bike.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT = Path(
    "data/raw/"
    "usd_rates_2024_2026_2026-12-14_13-18-20_063829_UTC.csv"
)

DEFAULT_OUTPUT_DIR = Path("data/processed")

REQUIRED_COLUMNS = [
    "Date",
    "Id",
    "Nominal",
    "Value",
    "VunitRate"
]

BUSINESS_KEY = ["Date", "Id"]

EXPECTED_ID = "R01235"

START_DATE = "2024-01-01"
END_DATE = "2026-12-01"


def log_step(
    journal,
    step,
    before,
    after,
    decision,
    field="Все поля",
    potential_loss="Нет"
):
    """Добавляет информацию об этапе очистки."""

    journal.append({
        "step": step,
        "field": field,
        "rows_before": before,
        "rows_after": after,
        "rows_removed": before - after,
        "decision": decision,
        "potential_loss": potential_loss
    })


def convert_types(df, journal):
    """Преобразует исходные типы данных."""

    before = len(df)
    out = df.copy()

    if set(out.columns) != set(REQUIRED_COLUMNS):
        raise ValueError("Некорректный набор столбцов")

    out["Date"] = pd.to_datetime(
        out["Date"],
        format="%d.%m.%Y",
        errors="raise"
    )

    out["Id"] = out["Id"].astype("string").str.strip()

    nominal = pd.to_numeric(
        out["Nominal"],
        errors="raise"
    )

    if (nominal.dropna() % 1 != 0).any():
        raise ValueError("Номинал должен быть целым числом")

    out["Nominal"] = nominal.astype("Int64")

    for column in ["Value", "VunitRate"]:
        out[column] = pd.to_numeric(
            out[column].str.replace(",", ".", regex=False),
            errors="raise"
        )

    log_step(
        journal,
        "01_convert_types",
        before,
        len(out),
        "Даты, идентификаторы и числа приведены к нужным типам"
    )

    return out


def drop_exact_duplicates(df, journal):
    """Удаляет полные копии записей."""

    before = len(df)

    out = df.drop_duplicates().copy()

    log_step(
        journal,
        "02_drop_exact_duplicates",
        before,
        len(out),
        "Удаляются только полные копии строк",
        potential_loss="Повторные копии наблюдений"
    )

    return out


def check_business_key(df, journal):
    """Проверяет уникальность бизнес-ключа."""

    before = len(df)

    conflicts = df[
        df.duplicated(
            subset=BUSINESS_KEY,
            keep=False
        )
    ]

    if not conflicts.empty:
        raise ValueError(
            "Обнаружены конфликтующие записи:\n"
            + conflicts.to_string(index=False)
        )

    log_step(
        journal,
        "03_check_business_key",
        before,
        len(df),
        "Составной ключ Date + Id уникален",
        field="Date, Id"
    )

    return df


def handle_missing_values(df, journal):
    """Проверяет наличие пропусков."""

    before = len(df)

    missing = df[REQUIRED_COLUMNS].isna().sum()

    if missing.sum() > 0:
        raise ValueError(
            "Обнаружены пропущенные значения:\n"
            + missing.to_string()
        )

    if df["Id"].eq("").any():
        raise ValueError("Обнаружен пустой идентификатор")

    log_step(
        journal,
        "04_handle_missing_values",
        before,
        len(df),
        "Пропуски отсутствуют. Заполнение не требуется"
    )

    return df


def check_impossible_values(df, journal):
    """Проверяет невозможные значения."""

    before = len(df)

    invalid = (
        (df["Nominal"] != 1)
        | (df["Id"] != EXPECTED_ID)
        | (df["Value"] <= 0)
        | (df["VunitRate"] <= 0)
        | (~np.isfinite(df["Value"]))
        | (~np.isfinite(df["VunitRate"]))
        | (~df["Date"].between(START_DATE, END_DATE))
        | (~np.isclose(
            df["Value"] / df["Nominal"].astype(float),
            df["VunitRate"],
            rtol=0,
            atol=0.00005
        ))
    )

    if invalid.any():
        raise ValueError(
            "Обнаружены некорректные записи:\n"
            + df.loc[invalid].to_string(index=False)
        )

    log_step(
        journal,
        "05_check_impossible_values",
        before,
        len(df),
        "Невозможные значения не обнаружены"
    )

    return df


def detect_outliers(df, journal):
    """Диагностирует выбросы методом IQR."""

    before = len(df)
    out = df.copy()

    q1 = out["VunitRate"].quantile(0.25)
    q3 = out["VunitRate"].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    out["is_outlier_iqr"] = (
        (out["VunitRate"] < lower)
        | (out["VunitRate"] > upper)
    )

    count = int(out["is_outlier_iqr"].sum())

    log_step(
        journal,
        "06_detect_outliers",
        before,
        len(out),
        (
            f"Выявлено потенциальных выбросов: {count}. "
            f"Границы IQR: {lower:.4f}–{upper:.4f}. "
            "Наблюдения сохранены, добавлен флаг выброса"
        ),
        field="VunitRate"
    )

    return out


def add_features(df, journal):
    """Добавляет признаки для дальнейшего анализа."""

    before = len(df)

    out = df.sort_values("Date").reset_index(drop=True)

    out["year"] = out["Date"].dt.year
    out["month"] = out["Date"].dt.month
    out["year_month"] = out["Date"].dt.strftime("%Y-%m")

    out["rate_change"] = out["VunitRate"].diff()

    out["rate_change_pct"] = (
        out["VunitRate"].pct_change(fill_method=None) * 100
    )

    log_step(
        journal,
        "07_add_features",
        before,
        len(out),
        "Добавлены календарные признаки и изменения курса",
        field="Date, VunitRate"
    )

    return out


def validate(df, journal):
    """Проверяет качество итогового набора."""

    before = len(df)

    assert not df.empty, "Итоговый набор пуст"

    assert df[REQUIRED_COLUMNS].notna().all().all(), (
        "Пропуски в исходных критических полях"
    )

    assert not df.duplicated(subset=BUSINESS_KEY).any(), (
        "Бизнес-ключ не уникален"
    )

    assert (df["Value"] > 0).all(), (
        "Курс должен быть положительным"
    )

    assert (df["VunitRate"] > 0).all(), (
        "Курс за единицу должен быть положительным"
    )

    assert np.isfinite(df["Value"]).all(), (
        "Курс должен быть конечным числом"
    )

    assert np.isfinite(df["VunitRate"]).all(), (
        "Курс за единицу должен быть конечным числом"
    )

    assert (df["Nominal"] == 1).all(), (
        "Некорректный номинал"
    )

    assert (df["Id"] == EXPECTED_ID).all(), (
        "Неизвестный идентификатор валюты"
    )

    assert df["Date"].between(
        START_DATE, END_DATE
    ).all(), "Дата вне исследуемого периода"

    assert df["Date"].is_monotonic_increasing, (
        "Нарушена хронология наблюдений"
    )

    assert np.isclose(
        df["Value"] / df["Nominal"].astype(float),
        df["VunitRate"],
        rtol=0,
        atol=0.00005
    ).all(), "Несоответствие курса и номинала"

    assert df["rate_change"].isna().sum() == 1, (
        "Некорректные пропуски в изменении курса"
    )

    assert df["rate_change_pct"].isna().sum() == 1, (
        "Некорректные пропуски в процентном изменении"
    )

    log_step(
        journal,
        "08_validate",
        before,
        len(df),
        "Все 14 проверок assert успешно пройдены"
    )

    return df


def clean_dataframe(raw):
    """Объединяет все функции в единый конвейер."""

    journal = []

    clean = (
        raw.copy()
        .pipe(convert_types, journal)
        .pipe(drop_exact_duplicates, journal)
        .pipe(check_business_key, journal)
        .pipe(handle_missing_values, journal)
        .pipe(check_impossible_values, journal)
        .pipe(detect_outliers, journal)
        .pipe(add_features, journal)
        .pipe(validate, journal)
    )

    return clean, pd.DataFrame(journal)


def build_quality_report(raw, clean, input_path):
    """Формирует отчёт о качестве результата."""

    return {
        "input_file": input_path.name,

        "input_sha256": hashlib.sha256(
            input_path.read_bytes()
        ).hexdigest(),

        "input_rows": int(len(raw)),

        "output_rows": int(len(clean)),

        "rows_removed": int(len(raw) - len(clean)),

        "retention_pct": round(
            len(clean) / len(raw) * 100, 2
        ),

        "input_columns": int(len(raw.columns)),

        "output_columns": int(len(clean.columns)),

        "raw_exact_duplicates": int(
            raw.duplicated().sum()
        ),

        "business_key_unique": bool(
            not clean.duplicated(
                subset=BUSINESS_KEY
            ).any()
        ),

        "critical_missing_values": int(
            clean[REQUIRED_COLUMNS].isna().sum().sum()
        ),

        "iqr_outliers": int(
            clean["is_outlier_iqr"].sum()
        ),

        "min_rate": round(
            float(clean["VunitRate"].min()), 4
        ),

        "max_rate": round(
            float(clean["VunitRate"].max()), 4
        ),

        "mean_rate": round(
            float(clean["VunitRate"].mean()), 4
        ),

        "first_date": clean["Date"].min().strftime("%Y-%m-%d"),

        "last_date": clean["Date"].max().strftime("%Y-%m-%d"),

        "assert_checks_passed": 14,

        "status": "success"
    }


def main():
    """Запускает очистку и сохраняет результаты."""

    parser = argparse.ArgumentParser(
        description="Очистка данных курса доллара США"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR
    )

    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Входной файл не найден: {args.input}"
        )

    raw = pd.read_csv(args.input, dtype=str)

    clean, journal = clean_dataframe(raw)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    clean_path = args.output_dir / "usd_clean.csv"

    journal_path = (
        args.output_dir / "cleaning_journal.csv"
    )

    report_path = (
        args.output_dir / "quality_report.json"
    )

    clean.to_csv(clean_path, index=False)

    journal.to_csv(journal_path, index=False)

    report = build_quality_report(
        raw,
        clean,
        args.input
    )

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nЖУРНАЛ ОЧИСТКИ")
    print(journal.to_string(index=False))

    print("\nОТЧЁТ О КАЧЕСТВЕ")
    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    ))

    print("\nВсе проверки пройдены.")
    print(f"Количество строк: {len(raw)} -> {len(clean)}")
    print(f"Очищенные данные: {clean_path}")
    print(f"Журнал очистки: {journal_path}")
    print(f"Отчёт о качестве: {report_path}")


if __name__ == "__main__":
    main()

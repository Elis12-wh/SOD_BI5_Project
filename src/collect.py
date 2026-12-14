# ДЗ № 2. Автоматический сбор данных и сырой снимок.
# Автор: Быкова Елизавета.
# Код разработан с использованием ChatGPT.

import csv
import time
import requests
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime, timezone


# Настройки источника данных
API_URL = "https://www.cbr.ru/scripts/XML_dynamic.asp"
CURRENCY_ID = "R01235"

TIMEOUT = 30
REQUEST_DELAY = 2

# Фиксированный период исследования
PERIODS = [
    ("01/01/2024", "31/12/2024"),
    ("01/01/2025", "31/12/2025"),
    ("01/01/2026", "01/12/2026")
]

# Путь к папке для сырых данных
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"

FIELDS = ["Date", "Id", "Nominal", "Value", "VunitRate"]


def fetch_data(start_date, end_date):
    """Получение XML-данных через API Банка России."""

    params = {
        "date_req1": start_date,
        "date_req2": end_date,
        "VAL_NM_RQ": CURRENCY_ID
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=TIMEOUT
    )

    response.raise_for_status()

    return response.content


def parse_xml(xml_data):
    """Извлечение записей из XML без очистки данных."""

    root = ET.fromstring(xml_data)

    if root.tag != "ValCurs":
        raise ValueError("Неожиданная структура XML-ответа")

    records = []

    for record in root.findall("Record"):
        records.append({
            "Date": record.get("Date"),
            "Id": record.get("Id"),
            "Nominal": record.findtext("Nominal"),
            "Value": record.findtext("Value"),
            "VunitRate": record.findtext("VunitRate")
        })

    if not records:
        raise ValueError("API вернул пустой набор данных")

    return records


def collect_data():
    """Сбор данных за три заданных периода."""

    all_records = []

    for index, (start_date, end_date) in enumerate(PERIODS):

        print(f"Сбор данных: {start_date} — {end_date}")

        xml_data = fetch_data(start_date, end_date)
        records = parse_xml(xml_data)

        all_records.extend(records)

        print(f"Получено записей: {len(records)}")

        # Пауза между запросами
        if index < len(PERIODS) - 1:
            time.sleep(REQUEST_DELAY)

    return all_records


def save_raw(records):
    """Сохранение нового сырого CSV-снимка."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    created_at = datetime.now(timezone.utc)

    timestamp = created_at.strftime(
        "%Y-%m-%d_%H-%M-%S_%f"
    )

    filename = f"usd_rates_2024_2026_{timestamp}_UTC.csv"
    file_path = RAW_DIR / filename

    with file_path.open(
        "x",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS
        )

        writer.writeheader()
        writer.writerows(records)

    return file_path, created_at


def main():
    """Основная функция программы."""

    print("=" * 50)
    print("Сбор официальных курсов доллара США")
    print("Источник: Банк России")
    print("Период: 01.01.2024 — 01.12.2026")
    print("=" * 50)

    try:
        records = collect_data()
        file_path, created_at = save_raw(records)

        print("\nСбор данных успешно завершён")
        print(f"Всего записей: {len(records)}")
        print(f"Количество столбцов: {len(FIELDS)}")
        print(f"Дата и время сбора: {created_at.isoformat()}")
        print(f"Файл: {file_path}")

        return 0

    except requests.exceptions.SSLError as error:
        print(f"Ошибка SSL-сертификата: {error}")

    except requests.exceptions.Timeout as error:
        print(f"Превышено время ожидания: {error}")

    except requests.exceptions.HTTPError as error:
        print(f"Ошибка HTTP: {error}")

    except requests.exceptions.ConnectionError as error:
        print(f"Ошибка подключения: {error}")

    except requests.exceptions.RequestException as error:
        print(f"Ошибка сетевого запроса: {error}")

    except ET.ParseError as error:
        print(f"Ошибка чтения XML: {error}")

    except ValueError as error:
        print(f"Ошибка данных: {error}")

    except OSError as error:
        print(f"Ошибка сохранения файла: {error}")

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

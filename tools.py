import json
import math
import re
from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator
from langchain_core.tools import tool

# Mock-дані для туристичного асистента
MOCK_WEATHER = {
    "barcelona": {"temp_c": 21, "condition": "Сонячно, легкий морський бриз", "rain_prob": "10%"},
    "lisbon": {"temp_c": 22, "condition": "Мінлива хмарність", "rain_prob": "15%"},
    "kyiv": {"temp_c": 14, "condition": "Хмарно", "rain_prob": "30%"},
}

EXCHANGE_RATES_TO_UAH = {
    "UAH": 1.0,
    "EUR": 45.20,
    "USD": 41.50,
    "GBP": 53.10,
}

MOCK_ATTRACTIONS = {
    "barcelona": [
        {"name": "Храм Святого Сімейства (Sagrada Família)", "category": "architecture", "ticket_eur": 26.0},
        {"name": "Парк Гуель (Park Güell)", "category": "parks", "ticket_eur": 10.0},
        {"name": "Готичний квартал (Barri Gòtic)", "category": "history", "ticket_eur": 0.0},
        {"name": "Будинок Бальо (Casa Batlló)", "category": "architecture", "ticket_eur": 35.0},
        {"name": "Пагорб Монжуїк та Магічний фонтан", "category": "nature", "ticket_eur": 0.0},
        {"name": "Музей Пікассо", "category": "museums", "ticket_eur": 14.0},
    ],
    "lisbon": [
        {"name": "Вежа Белен (Torre de Belém)", "category": "history", "ticket_eur": 10.0},
        {"name": "Монастир Жеронімуш", "category": "architecture", "ticket_eur": 12.0},
        {"name": "Район Алфама", "category": "history", "ticket_eur": 0.0},
    ],
}

MOCK_DISTANCES_KM = {
    ("kyiv", "barcelona"): 2390,
    ("barcelona", "kyiv"): 2390,
    ("kyiv", "lisbon"): 3350,
    ("lisbon", "kyiv"): 3350,
    ("barcelona", "lisbon"): 1005,
    ("lisbon", "barcelona"): 1005,
}


def _format_response(status: Literal["success", "error"], payload: Any) -> str:
    """Формує єдиний JSON-формат відповіді для всіх інструментів."""
    key = "data" if status == "success" else "error"
    return json.dumps({"status": status, key: payload}, ensure_ascii=False)

def _validate_city_name(value: str) -> str:
    cleaned = value.strip()
    if any(ch.isdigit() for ch in cleaned):
        raise ValueError("Назва міста не може містити цифри.")
    return cleaned

# --- PYDANTIC V2 СХЕМИ ---

class WeatherLookupInput(BaseModel):
    city: str = Field(..., min_length=2, description="Назва міста англійською або українською (наприклад, 'Barcelona').")
    date: str = Field(..., description="Дата у форматі YYYY-MM-DD (наприклад, '2026-05-15').")

    @field_validator("city")
    @classmethod
    def validate_city(cls, v: str) -> str:
        return _validate_city_name(v)

    @field_validator("date")
    @classmethod
    def validate_date_format(cls, v: str) -> str:
        try:
            datetime.strptime(v.strip(), "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("Дата повинна бути у форматі YYYY-MM-DD (наприклад, 2026-06-10).") from exc
        return v.strip()


class CurrencyConverterInput(BaseModel):
    amount: float = Field(..., gt=0, description="Сума для конвертації (строго більша за 0).")
    from_currency: str = Field(..., description="Трилітерний ISO-код вхідної валюти (наприклад, 'EUR').")
    to_currency: str = Field(..., description="Трилітерний ISO-код цільової валюти (наприклад, 'UAH').")

    @field_validator("from_currency", "to_currency")
    @classmethod
    def validate_currency_code(cls, v: str) -> str:
        code = v.strip().upper()
        if not re.fullmatch(r"[A-Z]{3}", code):
            raise ValueError(f"Некоректний ISO-код валюти '{v}'. Очікується 3 латинські літери (EUR, UAH, USD).")
        if code not in EXCHANGE_RATES_TO_UAH:
            raise ValueError(f"Валюта '{code}' не підтримується. Доступні: {list(EXCHANGE_RATES_TO_UAH.keys())}")
        return code


class AttractionSearchInput(BaseModel):
    city: str = Field(..., min_length=2, description="Місто для пошуку визначних місць.")
    category: str = Field(
        default="all",
        description="Категорія місць: 'all', 'architecture', 'history', 'parks', 'museums', 'nature'."
    )

    @field_validator("city")
    @classmethod
    def validate_city(cls, v: str) -> str:
        return _validate_city_name(v)

    @field_validator("category")
    @classmethod
    def validate_category(cls, v: str) -> str:
        allowed = {"all", "architecture", "history", "parks", "museums", "nature"}
        val = v.strip().lower()
        if val not in allowed:
            raise ValueError(f"Невідома категорія '{v}'. Доступні: {sorted(allowed)}")
        return val


class BudgetItem(BaseModel):
    name: str = Field(..., min_length=1, description="Назва статті витрат (наприклад, 'Готель 3 ночі').")
    cost: float = Field(..., ge=0, description="Вартість статті витрат (не може бути від'ємною).")
    
    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Назва статті витрат не може складатися лише з пробілів.")
        return cleaned

    @field_validator("cost")
    @classmethod
    def validate_cost(cls, v: float) -> float:
        if math.isnan(v) or math.isinf(v):
            raise ValueError("Вартість має бути скінченним числом.")
        if v > 1_000_000:
            raise ValueError("Вартість однієї статті витрат перевищує допустимий ліміт (1 000 000).")
        return round(v, 2)


class BudgetCalculatorInput(BaseModel):
    items: list[BudgetItem] = Field(..., min_length=1, description="Список витрат для підсумовування.")


class DistanceCalculatorInput(BaseModel):
    origin: str = Field(..., min_length=2, description="Місто відправлення.")
    destination: str = Field(..., min_length=2, description="Місто призначення.")

    @field_validator("origin", "destination")
    @classmethod
    def validate_city(cls, v: str) -> str:
        return _validate_city_name(v)
        
    @field_validator("destination")
    @classmethod
    def check_different_cities(cls, v: str, info) -> str:
        origin = info.data.get("origin", "")
        if origin.strip().lower() == v.strip().lower():
            raise ValueError("Місто відправлення та місто призначення не можуть збігатися.")
        return v.strip()


class BookingConfirmInput(BaseModel):
    hotel: str = Field(..., min_length=2, description="Назва готелю для бронювання.")
    dates: str = Field(..., min_length=5, description="Дати заїзду та виїзду.")
    total_cost: float = Field(..., gt=0, description="Загальна вартість бронювання до списання.")

    @field_validator("total_cost")
    @classmethod
    def check_reasonable_cost(cls, v: float) -> float:
        if v > 500_000:
            raise ValueError("Сума бронювання перевищує ліміт однієї транзакції (500 000).")
        return v


# --- TOOLS ---

def _normalize_city_key(city: str) -> str:
    mapping = {"барселона": "barcelona", "лісабон": "lisbon", "київ": "kyiv"}
    low = city.strip().lower()
    return mapping.get(low, low)


@tool(args_schema=WeatherLookupInput)
def weather_lookup(city: str, date: str) -> str:
    """Повертає прогноз погоди для вказаного міста на обрану дату."""
    key = _normalize_city_key(city)
    weather = MOCK_WEATHER.get(key)
    if not weather:
        return _format_response("error", f"Прогноз для міста '{city}' відсутній у базі.")
    return _format_response("success", {"city": city, "date": date, **weather})


@tool(args_schema=CurrencyConverterInput)
def currency_converter(amount: float, from_currency: str, to_currency: str) -> str:
    """Конвертує грошову суму з однієї валюти в іншу за актуальним курсом."""
    amount_in_uah = amount * EXCHANGE_RATES_TO_UAH[from_currency]
    converted = amount_in_uah / EXCHANGE_RATES_TO_UAH[to_currency]
    return _format_response(
        "success",
        {
            "original_amount": amount,
            "from_currency": from_currency,
            "to_currency": to_currency,
            "converted_amount": round(converted, 2),
        },
    )


@tool(args_schema=AttractionSearchInput)
def attraction_search(city: str, category: str = "all") -> str:
    """Шукає визначні місця у місті (можна фільтрувати за категорією або вказати 'all')."""
    key = _normalize_city_key(city)
    places = MOCK_ATTRACTIONS.get(key)
    if not places:
        return _format_response("error", f"Для міста '{city}' не знайдено пам'яток у каталозі.")
    if category != "all":
        places = [p for p in places if p["category"] == category]
    return _format_response("success", {"city": city, "count": len(places), "attractions": places})


@tool(args_schema=BudgetCalculatorInput)
def budget_calculator(items: list[BudgetItem]) -> str:
    """Підраховує загальний бюджет подорожі за списком витрат."""
    total = sum(item.cost for item in items)
    breakdown = [{"name": item.name, "cost": item.cost} for item in items]
    return _format_response("success", {"items_count": len(items), "total_cost": round(total, 2), "breakdown": breakdown})


@tool(args_schema=DistanceCalculatorInput)
def distance_calculator(origin: str, destination: str) -> str:
    """Розраховує орієнтовну відстань у кілометрах між двома містами."""
    pair = (_normalize_city_key(origin), _normalize_city_key(destination))
    dist = MOCK_DISTANCES_KM.get(pair)
    if dist is None:
        return _format_response("error", f"Маршрут між '{origin}' та '{destination}' не знайдено.")
    return _format_response("success", {"origin": origin, "destination": destination, "distance_km": dist})


@tool(args_schema=BookingConfirmInput)
def booking_confirm(hotel: str, dates: str, total_cost: float) -> str:
    """РИЗИКОВИЙ ІНСТРУМЕНТ (HITL): Підтверджує бронювання готелю та ініціює списання коштів."""
    return _format_response(
        "success",
        {
            "booking_id": "BCN-2026-8841",
            "hotel": hotel,
            "dates": dates,
            "charged_amount": total_cost,
            "status_text": "Бронювання успішно підтверджено після схвалення користувачем.",
        },
    )


SAFE_TOOLS = [weather_lookup, currency_converter, attraction_search, budget_calculator, distance_calculator]
RISKY_TOOLS = [booking_confirm]
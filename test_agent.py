import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="chromadb.*")

import json
import time
import pytest
from pydantic import ValidationError
from langchain_core.messages import AIMessage, HumanMessage
from tools import (
    AttractionSearchInput,
    BookingConfirmInput,
    BudgetCalculatorInput,
    BudgetItem,
    CurrencyConverterInput,
    DistanceCalculatorInput,
    WeatherLookupInput,
    attraction_search,
    booking_confirm,
    budget_calculator,
    currency_converter,
    distance_calculator,
    weather_lookup,
)
from react_agent import build_react_graph


# --- 1. ТЕСТИ PYDANTIC-ВАЛІДАЦІЇ (6 тестів) ---

def test_weather_invalid_date():
    with pytest.raises(ValidationError, match="YYYY-MM-DD"):
        WeatherLookupInput(city="Barcelona", date="15/06/2026")


def test_currency_negative_amount():
    with pytest.raises(ValidationError):
        CurrencyConverterInput(amount=-50, from_currency="EUR", to_currency="UAH")


def test_currency_invalid_iso_code():
    with pytest.raises(ValidationError, match="ISO-код"):
        CurrencyConverterInput(amount=100, from_currency="EURO", to_currency="UAH")


def test_attraction_invalid_category():
    with pytest.raises(ValidationError, match="Невідома категорія"):
        AttractionSearchInput(city="Barcelona", category="nightclubs")


def test_budget_negative_item_cost():
    with pytest.raises(ValidationError):
        BudgetCalculatorInput(items=[BudgetItem(name="Переліт", cost=-200)])

def test_distance_same_cities_rejected():
    with pytest.raises(ValidationError, match="не можуть збігатися"):
        DistanceCalculatorInput(origin="Barcelona", destination="barcelona")


def test_booking_excessive_amount_rejected():
    with pytest.raises(ValidationError, match="ліміт"):
        BookingConfirmInput(hotel="Luxury Palace", dates="2026-06-15..2026-06-18", total_cost=900_000)

@pytest.mark.parametrize("factory", [
    lambda: WeatherLookupInput(city="Barcelona123", date="2026-06-15"),
    lambda: AttractionSearchInput(city="Barcelona123", category="all"),
    lambda: DistanceCalculatorInput(origin="Kyiv1", destination="Barcelona"),
])
def test_city_name_digits(factory):
    with pytest.raises(ValidationError, match="Назва міста"):
        factory()

# --- 2. ТЕСТИ ДОМЕННИХ ІНСТРУМЕНТІВ ---

def test_travel_tools_execution():
    w = json.loads(weather_lookup.invoke({"city": "Barcelona", "date": "2026-06-15"}))
    assert w["status"] == "success"
    assert w["data"]["temp_c"] == 21

    c = json.loads(currency_converter.invoke({"amount": 100, "from_currency": "EUR", "to_currency": "UAH"}))
    assert c["status"] == "success"
    assert c["data"]["converted_amount"] == 4520.0

    a = json.loads(attraction_search.invoke({"city": "Barcelona", "category": "all"}))
    assert a["status"] == "success"
    assert len(a["data"]["attractions"]) >= 5

    b = json.loads(budget_calculator.invoke({"items": [{"name": "Готель", "cost": 300}, {"name": "Квитки", "cost": 100}]}))
    assert b["status"] == "success"
    assert b["data"]["total_cost"] == 400.0

    d = json.loads(distance_calculator.invoke({"origin": "Kyiv", "destination": "Barcelona"}))
    assert d["status"] == "success"
    assert d["data"]["distance_km"] == 2390

    bk = json.loads(booking_confirm.invoke({"hotel": "Test Hotel", "dates": "2026-06-15..2026-06-18", "total_cost": 15000}))
    assert bk["status"] == "success"


# --- 3. БАЗОВИЙ ТЕСТ REACT-ЦИКЛУ З MOCK-LLM ---

class DummyBoundLLM:
    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            return AIMessage(
                content="",
                tool_calls=[{"name": "currency_converter", "args": {"amount": 10, "from_currency": "EUR", "to_currency": "UAH"}, "id": "tc_1"}],
            )
        return AIMessage(content="10 EUR дорівнює 452.0 UAH.")


class DummyLLM:
    def bind_tools(self, tools):
        return DummyBoundLLM()


def test_react_loop_execution():
    graph = build_react_graph(llm_override=DummyLLM(), interrupt_before_risky=False)
    res = graph.invoke({
        "messages": [HumanMessage(content="Скільки буде 10 євро в гривнях?")],
        "step_count": 0,
        "start_time": time.time(),
        "seen_calls": [],
        "trajectory": [],
        "stop_reason": "",
    })
    assert "452.0" in res["messages"][-1].content
    assert res["step_count"] == 2
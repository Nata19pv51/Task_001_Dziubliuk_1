from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from config import get_embeddings
from tools import _format_response

# База знань для мандрівників
TRAVEL_KNOWLEDGE_DOCS = [
    Document(
        page_content="Правила в'їзду до Іспанії та країн Шенгенської зони для громадян України: необхідний біометричний закордонний паспорт (дійсний щонайменше 3 місяці після запланованої дати виїзду), туристичне медичне страхування та підтвердження фінансової спроможності (від 113 EUR на день на особу).",
        metadata={"topic": "visa_rules", "id": "doc_1"},
    ),
    Document(
        page_content="Громадський транспорт Барселони: найвигідніший квиток для туристів на 2–3 дні — картка T-casual (10 поїздок на метро, автобусах TMB та трамваях за ~12.15 EUR, діє для однієї особи) або проїзний Hola Barcelona Travel Card на 72 години (~25.50 EUR безлімітно, включно з метро з аеропорту).",
        metadata={"topic": "transport_barcelona", "id": "doc_2"},
    ),
    Document(
        page_content="Трансфер з аеропорту Барселони Ель-Прат (BCN) до центру (площа Каталонії): автобус Aerobús курсує кожні 5–10 хвилин, час у дорозі 35 хвилин, вартість квитка в один бік — 7.25 EUR (або 12.50 EUR туди-назад).",
        metadata={"topic": "airport_transfer", "id": "doc_3"},
    ),
    Document(
        page_content="Орієнтовні витрати на харчування та проживання в Барселоні на двох осіб: середній готель 3* коштує 110–140 EUR за ніч, обід (menú del día) у місцевому кафе — 15–20 EUR з людини, вечеря в ресторані з тапас — 25–35 EUR з людини.",
        metadata={"topic": "barcelona_prices", "id": "doc_4"},
    ),
    Document(
        page_content="Поради щодо планування маршруту в Барселоні: квитки у Sagrada Família та Park Güell необхідно купувати онлайн заздалегідь на конкретний час входу, оскільки в касах на місці квитки зазвичай розпродані. Ці дві локації зручно об'єднати в один день.",
        metadata={"topic": "barcelona_itinerary", "id": "doc_5"},
    ),
    Document(
        page_content="Готичний квартал (Barri Gòtic), бульвар Ла-Рамбла та ринок Бокерія розташовані в історичному центрі поруч одне з одним — їх оптимально планувати на пішохідну прогулянку в перший або другий день подорожі.",
        metadata={"topic": "barcelona_itinerary", "id": "doc_6"},
    ),
    Document(
        page_content="Пагорб Монжуїк (Montjuïc), Олімпійське кільце та Магічний фонтан найкраще відвідувати у другій половині дня, піднявшись канатною дорогою або фунікулером, щоб зустріти захід сонця з панорамою порту.",
        metadata={"topic": "barcelona_itinerary", "id": "doc_7"},
    ),
    Document(
        page_content="Безпека мандрівників у Барселоні: у туристичних зонах (метро, площа Каталонії, пляж Барселонета) поширені кишенькові крадіжки. Рекомендується тримати документи та готівку у внутрішніх кишенях або поясній сумці.",
        metadata={"topic": "safety_tips", "id": "doc_8"},
    ),
    Document(
        page_content="Політика скасування готельних бронювань: підтвердження бронювання (booking_confirm) списує кошти з картки одразу. Перед підтвердженням турист має перевірити точні дати заїзду, кількість гостей та умови безкоштовного скасування.",
        metadata={"topic": "booking_policy", "id": "doc_9"},
    ),
]

_VECTOR_STORE: Chroma | None = None


def get_vector_store() -> Chroma:
    """Лінива ініціалізація векторної бази ChromaDB з туристичними документами."""
    global _VECTOR_STORE
    if _VECTOR_STORE is None:
        _VECTOR_STORE = Chroma.from_documents(
            documents=TRAVEL_KNOWLEDGE_DOCS,
            embedding=get_embeddings(),
            collection_name="travel_planner_kb",
        )
    return _VECTOR_STORE


@tool
def search_travel_guides(query: str) -> str:
    """Пошук у базі знань мандрівника: правила в'їзду до ЄС, громадський транспорт, середні ціни в Барселоні, поради щодо маршруту та безпеки."""
    try:
        store = get_vector_store()
        docs = store.similarity_search(query, k=3)
        results = [{"doc_id": d.metadata.get("id"), "topic": d.metadata.get("topic"), "text": d.page_content} for d in docs]
        return _format_response("success", results)
    except Exception as exc:
        return _format_response("error", f"Помилка звернення до бази знань: {exc}")
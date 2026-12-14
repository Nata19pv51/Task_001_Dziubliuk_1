import json
import time
from typing import Annotated, TypedDict
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from config import MAX_STEPS, TIMEOUT_SECONDS, TRAJECTORY_LOG_PATH, get_llm
from rag import search_travel_guides
from tools import RISKY_TOOLS, SAFE_TOOLS

ALL_TOOLS = SAFE_TOOLS + [search_travel_guides] + RISKY_TOOLS
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}

SYSTEM_PROMPT = """Ти — професійний туристичний асистент «Travel Planner».
Твої інструменти:
- weather_lookup, attraction_search, currency_converter, budget_calculator, distance_calculator
- search_travel_guides (база знань із порадами про транспорт, ціни в євро, правила в'їзду та логістику маршруту)
- booking_confirm (бронювання готелю — ризикова операція)

Правила роботи:
1. Використовуй search_travel_guides для уточнення вартості готелів, харчування, транспорту та логістики в місті.
2. Усі суми у фінальній відповіді обов'язково перераховуй у потрібну користувачу валюту через currency_converter.
3. Відповідай структуровано та українською мовою."""


class ReActState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    step_count: int
    start_time: float
    seen_calls: list[str]
    trajectory: list[dict]
    stop_reason: str


def build_react_graph(llm_override=None, checkpointer=None, interrupt_before_risky: bool = True):
    """Будує ReAct-граф із захистом (max_steps, timeout, детекція повторів) та логуванням траєкторії."""
    llm = (llm_override or get_llm()).bind_tools(ALL_TOOLS)

    def agent_node(state: ReActState) -> dict:
        steps = state.get("step_count", 0) + 1
        elapsed = time.time() - state.get("start_time", time.time())
        trajectory = list(state.get("trajectory", []))

        # Захист 1: ліміт кроків
        if steps > MAX_STEPS:
            msg = AIMessage(content="Виконання зупинено: досягнуто максимальної кількості кроків (max_steps=10).")
            trajectory.append({"step": steps, "event": "guard_max_steps"})
            return {"messages": [msg], "step_count": steps, "trajectory": trajectory, "stop_reason": "max_steps"}

        # Захист 2: ліміт часу виконання
        if elapsed > TIMEOUT_SECONDS:
            msg = AIMessage(content="Виконання зупинено: перевищено таймаут (120 секунд).")
            trajectory.append({"step": steps, "event": "guard_timeout", "elapsed_sec": round(elapsed, 2)})
            return {"messages": [msg], "step_count": steps, "trajectory": trajectory, "stop_reason": "timeout"}

        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response: AIMessage = llm.invoke(messages)

        trajectory.append({
            "step": steps,
            "node": "llm",
            "tool_calls": [{"name": tc["name"], "args": tc["args"]} for tc in (response.tool_calls or [])],
            "content_preview": (response.content or "")[:200],
        })
        return {"messages": [response], "step_count": steps, "trajectory": trajectory}

    def safe_tools_node(state: ReActState) -> dict:
        """Виконує безпечні інструменти та блокує дублікати викликів."""
        last_msg = state["messages"][-1]
        if not isinstance(last_msg, AIMessage):
            return {"messages": []}
        seen_calls = list(state.get("seen_calls", []))
        trajectory = list(state.get("trajectory", []))
        tool_messages = []

        for tc in last_msg.tool_calls:
            if tc["name"] == "booking_confirm":
                continue
            signature = f"{tc['name']}:{json.dumps(tc['args'], sort_keys=True)}"
            # Захист 3: детекція повторних викликів з тими самими аргументами
            if signature in seen_calls:
                obs = json.dumps(
                    {"status": "error", "error": "Повторний виклик інструмента з тими самими параметрами заблоковано."},
                    ensure_ascii=False,
                )
                trajectory.append({"node": "guard_duplicate_call", "signature": signature})
            else:
                seen_calls.append(signature)
                obs = TOOLS_BY_NAME[tc["name"]].invoke(tc["args"])
                trajectory.append({"node": "safe_tool", "tool": tc["name"], "output_preview": str(obs)[:250]})

            tool_messages.append(ToolMessage(content=str(obs), tool_call_id=tc["id"]))

        return {"messages": tool_messages, "seen_calls": seen_calls, "trajectory": trajectory}

    def risky_tools_node(state: ReActState) -> dict:
        """Вузол для підтвердження бронювання (переривається через interrupt_before)."""
        last_msg = state["messages"][-1]
        if not isinstance(last_msg, AIMessage):
            return {"messages": []}
        trajectory = list(state.get("trajectory", []))
        tool_messages = []

        for tc in last_msg.tool_calls:
            if tc["name"] == "booking_confirm":
                obs = TOOLS_BY_NAME[tc["name"]].invoke(tc["args"])
                trajectory.append({"node": "risky_tool_executed", "tool": tc["name"], "args": tc["args"]})
                tool_messages.append(ToolMessage(content=str(obs), tool_call_id=tc["id"]))

        return {"messages": tool_messages, "trajectory": trajectory}

    def route_after_agent(state: ReActState) -> str:
        if state.get("stop_reason"):
            return END
        last_msg = state["messages"][-1]
        if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
            return END
        if any(tc["name"] == "booking_confirm" for tc in last_msg.tool_calls):
            return "risky_tools"
        return "safe_tools"

    graph = StateGraph(ReActState)
    graph.add_node("agent", agent_node)
    graph.add_node("safe_tools", safe_tools_node)
    graph.add_node("risky_tools", risky_tools_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"safe_tools": "safe_tools", "risky_tools": "risky_tools", END: END})
    graph.add_edge("safe_tools", "agent")
    graph.add_edge("risky_tools", "agent")

    interrupts = ["risky_tools"] if interrupt_before_risky else []
    return graph.compile(checkpointer=checkpointer, interrupt_before=interrupts)


def save_trajectory_log(trajectory: list[dict], path: str = TRAJECTORY_LOG_PATH) -> None:
    """Зберігає лог траєкторії роботи агента у JSON-файл."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(trajectory, f, ensure_ascii=False, indent=2)
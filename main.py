import sqlite3
import time
import argparse
from typing import cast
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from plan_execute import build_plan_execute_app, PlanExecuteState
from react_agent import build_react_graph


def demo_barcelona_plan_and_checkpoint():
    print("=== 1. ДЕМОНСТРАЦІЯ PLAN-AND-EXECUTE + SQLITESAVER ===")
    app = build_plan_execute_app()
    config: RunnableConfig = {"configurable": {"thread_id": "barcelona_trip_thread_1"}}

    task = (
        "Сплануй триденну подорож до Барселони для двох осіб на 2026-06-15: "
        "з'ясуй погоду, знайди 5 визначних місць, порахуй приблизний бюджет у гривнях, "
        "запропонуй маршрут по днях."
    )
    initial_state = cast(
        PlanExecuteState,
        {"task": task, "past_steps": [], "trajectory": []},
    )
    result = app.invoke(initial_state, config=config)
    print("\nГотовий план подорожі:\n", result["response"])

    # Отримання знімку стану через get_state()
    snapshot = app.get_state(config)
    print("\nПеревірка get_state() — збережено кроків у чекпоїнті:", len(snapshot.values.get("past_steps", [])))


def demo_hitl_booking():
    print("\n=== 2. ДЕМОНСТРАЦІЯ HUMAN-IN-THE-LOOP (APPROVE ТА REJECT БРОНЮВАННЯ) ===")
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    react_app = build_react_graph(checkpointer=checkpointer, interrupt_before_risky=True)

    # Сценарій A: Відхилення бронювання (Reject)
    print("--- Сценарій А: Відхилення операції користувачем (REJECT) ---")
    cfg_reject: RunnableConfig = {"configurable": {"thread_id": "booking_reject_demo"}}
    react_app.invoke(
        {
            "messages": [HumanMessage(content="Забронюй готель 'Hotel Barcelona Center' на дати 2026-06-15..2026-06-18 за 16500 грн.")],
            "step_count": 0,
            "start_time": time.time(),
            "seen_calls": [],
            "trajectory": [],
            "stop_reason": "",
        },
        config=cfg_reject,
    )
    paused_state = react_app.get_state(cfg_reject)
    print("Граф зупинено перед вузлом:", paused_state.next)

    # Користувач відхиляє списання коштів
    last_ai = paused_state.values["messages"][-1]
    tc_id = last_ai.tool_calls[0]["id"]
    react_app.update_state(
        cfg_reject,
        {"messages": [ToolMessage(content='{"status": "rejected", "error": "Користувач скасував бронювання готелю."}', tool_call_id=tc_id)]},
        as_node="risky_tools",
    )
    res_reject = react_app.invoke(None, config=cfg_reject)
    print("Відповідь агента після REJECT:", res_reject["messages"][-1].content)

    # Сценарій B: Затвердження бронювання (Approve)
    print("--- Сценарій Б: Підтвердження операції користувачем (APPROVE) ---")
    cfg_approve: RunnableConfig = {"configurable": {"thread_id": "booking_approve_demo"}}
    react_app.invoke(
        {
            "messages": [HumanMessage(content="Забронюй готель 'Hotel Barcelona Center' на дати 2026-06-15..2026-06-18 за 16500 грн.")],
            "step_count": 0,
            "start_time": time.time(),
            "seen_calls": [],
            "trajectory": [],
            "stop_reason": "",
        },
        config=cfg_approve,
    )
    # Користувач підтверджує операцію — відновлюємо виконання з місця переривання
    res_approve = react_app.invoke(None, config=cfg_approve)
    print("Відповідь агента після APPROVE:", res_approve["messages"][-1].content)

def main() -> None:
    parser = argparse.ArgumentParser(description="Demo for Plan-and-Execute and ReAct with checkpointing.")
    parser.add_argument(
        "mode",
        nargs="?",
        default="all",
        choices=["plan_execute", "hitl_booking", "all"], 
        help="Режим запуску: plan_execute, hitl_booking або all (за замовчуванням)",
    )
    args = parser.parse_args()
    
    if args.mode in ("plan_execute","all"):
        demo_barcelona_plan_and_checkpoint()
    if args.mode in ("hitl_booking", "all"):
        demo_hitl_booking()       

if __name__ == "__main__":
    main()
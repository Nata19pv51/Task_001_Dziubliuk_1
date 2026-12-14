import sqlite3
import time
from typing import Annotated, Literal, Optional, TypedDict, cast
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from config import SQLITE_DB_PATH, get_llm
from react_agent import build_react_graph, save_trajectory_log


class Plan(BaseModel):
    steps: list[str] = Field(
        ...,
        min_length=1,
        max_length=6,
        description="Впорядкований список кроків планування подорожі."
    )


class ReplanDecision(BaseModel):
    action: Literal["continue", "finish"] = Field(
        ...,
        description="'finish', якщо зібрано всю інформацію (погода, 5 місць, бюджет у грн, маршрут по днях); 'continue' — якщо треба виконати ще кроки."
    )
    updated_steps: list[str] = Field(
        default_factory=list,
        description="Актуальний список кроків, що залишилися (якщо action == 'continue')."
    )
    final_response: Optional[str] = Field(
        default=None,
        description="Готовий план подорожі по днях із бюджетом у гривнях (якщо action == 'finish')."
    )


class PlanExecuteState(TypedDict):
    task: str
    plan: list[str]
    past_steps: Annotated[list[tuple[str, str]], lambda a, b: a + b]
    response: str
    trajectory: list[dict]


def build_plan_execute_app(db_path: str = SQLITE_DB_PATH):
    """Створює Plan-and-Execute агента зі збереженням стану у SqliteSaver."""
    planner_llm = get_llm().with_structured_output(Plan)
    replanner_llm = get_llm().with_structured_output(ReplanDecision)
    executor_react = build_react_graph(interrupt_before_risky=False)

    def planner_node(state: PlanExecuteState) -> dict:
        prompt = (
            "Ти — планувальник подорожей. Розбий запит туриста на 3–5 конкретних послідовних кроків.\n"
            "Доступні інструменти виконавця: weather_lookup, attraction_search, search_travel_guides, "
            "budget_calculator, currency_converter, distance_calculator.\n"
            f"Запит користувача: {state['task']}"
        )
        plan_obj = cast(Plan, planner_llm.invoke(prompt))
        traj = list(state.get("trajectory", []))
        traj.append({"phase": "planner", "generated_plan": plan_obj.steps})
        return {"plan": plan_obj.steps, "trajectory": traj}

    def executor_node(state: PlanExecuteState) -> dict:
        current_step = state["plan"][0]
        done_summary = "\n".join(f"- {s}: {r}" for s, r in state.get("past_steps", []))
        step_prompt = (
            f"Загальна задача: {state['task']}\n"
            f"Вже виконані кроки:\n{done_summary or 'Немає'}\n\n"
            f"Виконай поточний крок плану: {current_step}"
        )
        res = executor_react.invoke({
            "messages": [HumanMessage(content=step_prompt)],
            "step_count": 0,
            "start_time": time.time(),
            "seen_calls": [],
            "trajectory": [],
            "stop_reason": "",
        })
        step_output = res["messages"][-1].content
        traj = list(state.get("trajectory", []))
        traj.append({
            "phase": "executor",
            "step": current_step,
            "react_trace": res.get("trajectory", []),
            "result": step_output,
        })
        return {
            "past_steps": [(current_step, step_output)],
            "plan": state["plan"][1:],
            "trajectory": traj,
        }

    def replanner_node(state: PlanExecuteState) -> dict:
        completed = "\n".join(f"Крок: {s}\nРезультат: {r}" for s, r in state.get("past_steps", []))
        remaining = "\n".join(f"- {s}" for s in state.get("plan", []))
        prompt = (
            f"Запит туриста: {state['task']}\n\n"
            f"Виконані кроки та результати:\n{completed}\n\n"
            f"Кроки, що залишилися:\n{remaining or 'Порожньо'}\n\n"
            "Оціни повноту зібраної інформації. Якщо є погода, 5 визначних місць, орієнтовний бюджет у гривнях "
            "та логіка розподілу по днях — обери action='finish' і сформуй структурований план поїздки у final_response. "
            "Інакше обери action='continue' та онови updated_steps."
        )
        decision = cast(ReplanDecision, replanner_llm.invoke(prompt))
        traj = list(state.get("trajectory", []))
        traj.append({"phase": "replanner", "action": decision.action, "updated_steps": decision.updated_steps})

        if decision.action == "finish" or not decision.updated_steps:
            final_text = decision.final_response or completed
            save_trajectory_log(traj)
            return {"response": final_text, "plan": [], "trajectory": traj}

        return {"plan": decision.updated_steps, "trajectory": traj}

    def should_continue(state: PlanExecuteState) -> str:
        if state.get("response"):
            return END
        return "executor"

    conn = sqlite3.connect(db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    workflow = StateGraph(PlanExecuteState)
    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("replanner", replanner_node)

    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "executor")
    workflow.add_edge("executor", "replanner")
    workflow.add_conditional_edges("replanner", should_continue, {"executor": "executor", END: END})

    return workflow.compile(checkpointer=checkpointer)
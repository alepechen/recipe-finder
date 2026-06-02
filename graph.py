from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from typing import Literal
from state import DietPlanState
from nodes import (
    router,
    act_new_plan,
    act_replace,
    execute_searches,
    update_shopping_list,
    reply,
)

def route_intent(state: DietPlanState) -> Literal["act_new_plan", "act_replace", "reply"]:
    return {"new_plan": "act_new_plan", "replace_meal": "act_replace","clarify": "reply"}[state["intent"]]

def build_graph():
    builder = StateGraph(DietPlanState)
    builder.add_node("router", router)

    builder.add_node("act_new_plan", act_new_plan)
    builder.add_node("act_replace", act_replace)
    builder.add_node("execute_searches", execute_searches)
    builder.add_node("update_shopping_list", update_shopping_list)
    builder.add_node("reply", reply)
 
    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        route_intent,
        {
            "act_new_plan": "act_new_plan",
            "act_replace": "act_replace",
            "reply": "reply",
        }
    )
    builder.add_edge("act_new_plan", "execute_searches")
    builder.add_edge("act_replace", "execute_searches")
    builder.add_edge("execute_searches", "update_shopping_list")
    builder.add_edge("update_shopping_list", "reply")
    builder.add_edge("reply", END)

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)
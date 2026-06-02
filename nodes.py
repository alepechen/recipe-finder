
from __future__ import annotations

from pathlib import Path
from typing import Literal
import logging
from helpers import _parse_replacement, _build_search_plan,_llm_extract_plan_info,_build_meal_plan_text,_search_queries,_normalize_keywords,_find_recipes_via_mcp
from mcp_client import mcp_call
from state import DietPlanState

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [AGENT] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("main")
logging.getLogger("httpx").setLevel(logging.WARNING)      # silence HTTP noise
logging.getLogger("langgraph").setLevel(logging.WARNING)


KNOWN_GOALS = {"keto", "vegan", "vegetarian", "low-carb", "high-protein", "mediterranean"}

def router(state: DietPlanState) -> dict:
    query = state.get("user_query", "")
    history = state.get("conversation_history") or []
    parsed = _parse_replacement(query)
    
    if parsed:
        replace_day, replace_meal = parsed
        return {
            "intent": "replace_meal",
            "replace_day": replace_day,
            "replace_meal": replace_meal,
            "is_follow_up": True,
            "conversation_history": [*history, {"role": "user", "content": query}],
            "turn_count": state.get("turn_count", 0) + 1,
        }

    data = _llm_extract_plan_info(query, history)   # extracted once
    goal = (data.get("dietary_goal") or "").lower().strip()
    num_days = int(data.get("num_days") or 0)

    missing = []
    if not goal:
        missing.append("dietary goal")
    elif goal not in KNOWN_GOALS:
        missing.append(f"a recognised goal (got '{goal}'; options: {', '.join(sorted(KNOWN_GOALS))})")
    if not num_days:
        missing.append("number of days")

    if missing:
        return {
            "intent": "clarify",
            "clarification_question": f"Please provide: {', '.join(missing)}.",
            "conversation_history": [*history, {"role": "user", "content": query}],
        }

    return {
        "intent": "new_plan",
        "dietary_goal": goal,
        "num_days": num_days,
        "is_follow_up": False,
        "conversation_history": [*history, {"role": "user", "content": query}],
        "turn_count": state.get("turn_count", 0) + 1,
    }

def act_new_plan(state: DietPlanState) -> dict:
    num_days = state["num_days"]
    MEALS = ["breakfast", "lunch", "dinner"]
    meal_slots = [
        {"day": d, "meal": m}
        for d in range(1, num_days + 1)
        for m in MEALS
    ]
    plan = _build_search_plan(state["dietary_goal"], meal_slots)
    return {"meal_slots": meal_slots, "meal_plan": [], "search_plan": plan, "step_count": len(plan.get("queries", []))}

def act_replace(state: DietPlanState) -> dict:
    meal_slots = [{"day": state["replace_day"], "meal": state["replace_meal"]}]
    current = next((m["recipe_name"] for m in state.get("meal_plan", [])
                    if m["day"] == state["replace_day"] and m["meal"] == state["replace_meal"]), "")
    plan = _build_search_plan(state["dietary_goal"], meal_slots, current_recipe=current)
    return {"meal_slots": meal_slots, "search_plan": plan, "step_count": len(plan.get("queries", []))}


def reply(state: DietPlanState) -> dict:
    if state.get("intent") == "clarify":
        text = f"Before we plan your meals:\n\n{state['clarification_question']}"
    else:
        text = _build_meal_plan_text(state)   # current format_response logic
    history = [*state.get("conversation_history", []), {"role": "assistant", "content": text[:500]}]
    return {"formatted_response": text, "conversation_history": history}

def execute_searches(state: DietPlanState) -> dict:
    meal_plan = list(state.get("meal_plan") or [])
    meal_slots = state.get("meal_slots") or []
    queries = _search_queries(state)
    log.debug("→ execute_searches | %d queries", len(_search_queries(state)))
    
    used_ids: set[int] = {entry["recipe_id"] for entry in meal_plan}
    for slot, query in zip(meal_slots, queries):
        day = slot["day"]
        meal = slot["meal"]
        keywords = _normalize_keywords(query.get("keywords") or [])
        exclude = _normalize_keywords(query.get("exclude_keywords") or [])
 
        recipes = _find_recipes_via_mcp(
            keywords=keywords,
            exclude_keywords=exclude,
            used_ids=used_ids,
            limit=1,
        )
 
        if not recipes:
            log.debug("  day=%s meal=%s keywords=%s → NO MATCH", day, meal, keywords)
            continue   
        recipe = recipes[0]
        log.debug("  day=%s meal=%s keywords=%s → %s", day, meal, keywords, recipe.get("name") if recipes else "NO MATCH")
        used_ids.add(recipe.get("id", ""))
        meal_plan = [e for e in meal_plan if not (e["day"] == day and e["meal"] == meal)]
        meal_plan.append(
            {
                "day": day,
                "meal": meal,
                "recipe_id": recipe.get("id", ""),
                "recipe_name": recipe.get("name", ""),
                "ingredients": recipe.get("ingredients", ""),
            }
        )
        log.debug("← execute_searches | meal_plan entries=%d", len(meal_plan))  
    return {"meal_plan": meal_plan}


def update_shopping_list(state: DietPlanState) -> dict:
    log.debug("→ update_shopping_list | %d meal entries", len(state.get("meal_plan") or []))
    mcp_call("shopping_list_create", {})

    for entry in state.get("meal_plan") or []:
        raw = str(entry.get("ingredients", ""))
        ingredients = [p.strip() for p in raw.split(",") if p.strip()]
        if ingredients:
            mcp_call("shopping_list_add", {"ingredients": ingredients})

    result = mcp_call("shopping_list_get", {})
    items = (
        result[0].get("items", [])
        if result and isinstance(result[0], dict)
        else []
)   
    return {"shopping_list": items}


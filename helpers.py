from __future__ import annotations
import json
import re
import logging
from groq_client import _groq_client
from mcp_client import mcp_call, mcp_read_resource
from state import DietPlanState

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [AGENT] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("main")
logging.getLogger("httpx").setLevel(logging.WARNING)      # silence HTTP noise
logging.getLogger("langgraph").setLevel(logging.WARNING)

def make_state(question: str) -> dict:
    return {"user_query": question}


def print_result(question: str, result: dict) -> None:
    bar = "=" * 60
    print(f"\n{bar}")
    print(f"  Q: {question[:80]}")
    print(bar)
    print(f"  needs_clarification : {result.get('needs_clarification')}")
    if result.get("needs_clarification"):
        cq = result.get("clarification_question") or ""
        print(f"  clarification       : {cq[:100]}")
    print(f"  meal_plan entries   : {len(result.get('meal_plan') or [])}")
    preview = (result.get("formatted_response") or "")[:400]
    print(f"  formatted_response  :\n{preview or '(empty)'}")

def _history_text(history: list[dict[str, str]], limit: int = 6) -> str:
    if not history:
        return "(none)"
    lines = []
    for turn in history[-limit:]:
        lines.append(f"{turn.get('role', 'user')}: {turn.get('content', '')}")
    return "\n".join(lines)

_REPLACE_RE = re.compile(
    r"replace\s+(breakfast|lunch|dinner)\s+day\s+(\d+)|"
    r"replace\s+day\s+(\d+)\s+(breakfast|lunch|dinner)",
    re.IGNORECASE,
)
 
def _parse_replacement(query: str) -> tuple[int, str] | None:
    m = _REPLACE_RE.search(query)
    if not m:
        return None
    meal = (m.group(1) or m.group(4)).lower()
    day  = int(m.group(2) or m.group(3))
    return day, meal

def pull_ingredients(goal: str) -> dict:
    guidelines: dict = mcp_read_resource("metadata://dietary-guidelines") or {}
    rule = guidelines.get(goal, {})
    seek_ingredients: list[str] = rule.get("seek", [])
    avoid_ingredients: list[str] = rule.get("avoid", [])
    seek_hint = ", ".join(seek_ingredients) if seek_ingredients else ""
    avoid_hint = ", ".join(avoid_ingredients) if avoid_ingredients else ""
    return {"seek": seek_hint,"avoid": avoid_hint}

def _build_search_plan(goal: str, meal_slots: list[dict], current_recipe: str = "") -> dict:
    guidelines = pull_ingredients(goal)
    seek_hint = guidelines["seek"]
    avoid_hint = guidelines["avoid"]
    prompt = _compose_prompt(goal, meal_slots, seek_hint, avoid_hint, current_recipe)
    return _llm_meal_search_plan(prompt)

def _llm_extract_plan_info(query, history) -> dict:
    client = _groq_client()

    log.debug("→ extract_user_info | query=%r", query)
    prompt = f"""
Extract meal planning information from the user request.

Conversation so far:
{_history_text(history)}

Return JSON only:
{{
  "dietary_goal": "dietary goal string or null",
  "num_days": integer or null,
}}

Current user request:
{query}
"""
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    data = json.loads(response.choices[0].message.content or "{}")

    dietary_goal = data.get("dietary_goal") or ""
  
    num_days = data.get("num_days") or 0
    num_days = int(num_days)
   
    log.debug("← extract_user_info | goal=%r days=%s follow_up=%s", dietary_goal, num_days)
    return {
        "dietary_goal": dietary_goal,
        "num_days": num_days,
    }

import json


def _compose_prompt(
    goal: str,
    meal_slots: list[dict],
    seek_hint: str,
    avoid_hint: str,
    current_recipe: str = "",
) -> str:
    mode = "replacement" if current_recipe.strip() else "plan_generation"

    
    if mode == "replacement":
        replace_day = meal_slots[0]["day"]
        replace_meal = meal_slots[0]["meal"]
        return f"""
You are replacing a recipe in a meal plan.

Replace:
- Day: {replace_day}
- Meal: {replace_meal}

Current recipe:
{current_recipe}

Your task:
Generate ONE search query for a recipe database.

Ingredients typical for this diet (USE these as keywords):
  seek  → {seek_hint}

Ingredients to avoid for this diet (USE these as exclude_keywords):
  avoid → {avoid_hint}

Rules:
- Pick 1-3 keywords from the SEEK list above per query
- Put relevant items from the AVOID list into exclude_keywords
- Use different seek keywords across meals so each day varies
- ONLY use single ingredient words — never abstract words

Return ONLY JSON:

{{
  "queries": [
    {{
      "day": {replace_day},
      "meal_slot": "{replace_meal}",
      "keywords": ["..."],
      "exclude_keywords": []
    }}
  ]
}}
"""
       

    return f"""
You are selecting search keywords for a recipe database.
Dietary goal: {goal}

Fill keywords for these exact slots — do not add or remove any:
{json.dumps(meal_slots, indent=2)}

Ingredients typical for this diet (USE these as keywords):
  seek  → {seek_hint}

Ingredients to avoid for this diet (USE these as exclude_keywords):
  avoid → {avoid_hint}

Rules:
- Pick 2-3 keywords from the SEEK list above per slot
- Put relevant items from the AVOID list into exclude_keywords
- Use different seek keywords across slots so meals vary
- ONLY use single ingredient words — never abstract words like "healthy", "protein", "breakfast"

Return JSON with exactly {len(meal_slots)} entries, one per slot above:
{{
  "queries": [
    {{
      "day": 1,
      "meal_slot": "breakfast",
      "keywords": ["egg", "butter"],
      "exclude_keywords": {json.dumps(avoid_hint.split(", ")[:4])}
    }}
  ]
}}
"""



def _llm_meal_search_plan(prompt: str) -> dict[str, Any]:
    client = _groq_client()
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    try:
        parsed = json.loads(response.choices[0].message.content or "{}")
        queries = parsed.get("queries", [])
        if not isinstance(queries, list):
            queries = []
        return {
            "queries": queries,
        }
    except (json.JSONDecodeError, TypeError):
        return {"queries": []}
    

def _normalize_keywords(keywords):
    if not keywords:
        return []
    return [k.strip().lower() for k in keywords]


def _search_queries(state: DietPlanState) -> list[dict]:
    plan = state.get("search_plan") or {}
    if isinstance(plan, list):
        return plan
    if isinstance(plan, dict):
        queries = plan.get("queries", [])
        return queries if isinstance(queries, list) else []
    return []


def _find_recipes_via_mcp(
    keywords: list[str],
    exclude_keywords: list[str] | None = None,
    used_ids: set[int] | None = None,
    limit: int = 1,
) -> list[dict]:
    used_ids_list = list(used_ids or [])
    result = mcp_call(
        "recipe_finder",
        {
            "keywords": keywords,
            "exclude_keywords": exclude_keywords or [],
            "used_ids": used_ids_list,
            "limit": limit,
        },
    )
    log.debug("_find_recipes_via_mcp | raw type=%s value=%s", type(result).__name__, result)
    
    return result

def _build_meal_plan_text(state: DietPlanState) -> dict:
    MEAL_ORDER = {"breakfast": 0, "lunch": 1, "dinner": 2}
    lines: list[str] = []
    meal_plan = sorted(
        state.get("meal_plan") or [],
        key=lambda e: (e.get("day", 0), MEAL_ORDER.get(e.get("meal", ""), 99)),
    )

    if meal_plan:
        lines.append("## Meal Plan\n")
        current_day = None
        for entry in meal_plan:
            day = entry.get("day")
            if day != current_day:
                current_day = day
                lines.append(f"\n### Day {day}\n")
            meal = entry.get("meal", "").capitalize()
            name = entry.get("recipe_name", "TBD")
            lines.append(f"- **{meal}**: {name}")

    if state.get("shopping_list"):
        lines.append("\n## Shopping List\n")
        for item in state.get("shopping_list") or []:
            lines.append(f"- {item}")

    if not lines:
        lines.append(
            "No meals could be planned. Please start again with a different "
            "dietary goal or simpler ingredient ideas."
        )

    text = "\n".join(lines)
    history = list(state.get("conversation_history") or [])
    history.append({"role": "assistant", "content": text[:500]})

    return text

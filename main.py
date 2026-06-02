"""Meal planning agent: LangGraph + Groq + MCP tools.

Run:
  pip install -r requirements.txt
  # Option A: put GROQ_API_KEY in .env next to main.py (loaded automatically)
  # Option B: export GROQ_API_KEY=your_key_here
  python main.py
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal
import logging
from dotenv import load_dotenv
from groq import Groq

load_dotenv(Path(__file__).parent / ".env")
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from typing_extensions import TypedDict

# ── MCP client (one stdio session per graph invoke) ───────────────────────────

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [AGENT] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("main")
logging.getLogger("httpx").setLevel(logging.WARNING)      # silence HTTP noise
logging.getLogger("langgraph").setLevel(logging.WARNING)
MCP_SERVER_PATH = Path(__file__).parent / "mcp_server.py"
_active_mcp: "MCPSession | None" = None


class MCPSession:
    """Keeps one MCP subprocess alive so in-server shopping list state persists."""

    def __enter__(self) -> "MCPSession":
        self._loop = asyncio.new_event_loop()
        params = StdioServerParameters(command=sys.executable, args=[str(MCP_SERVER_PATH)])
        self._stdio_cm = stdio_client(params)
        read, write = self._loop.run_until_complete(self._stdio_cm.__aenter__())
        self._session_cm = ClientSession(read, write)
        self._session = self._loop.run_until_complete(self._session_cm.__aenter__())
        self._loop.run_until_complete(self._session.initialize())
        return self

    def __exit__(self, *args: object) -> None:
        self._loop.run_until_complete(self._session_cm.__aexit__(None, None, None))
        self._loop.run_until_complete(self._stdio_cm.__aexit__(None, None, None))
        self._loop.close()

    def _parse(self, content) -> list[dict]:
    
        if content is None:
            return []

        # Already a list of dicts? Return as-is
        if isinstance(content, list):
            return [r for r in content if isinstance(r, dict)]

        # Already a dict? Wrap in list
        if isinstance(content, dict):
            return [content]

        # If string, try JSON parse
        if isinstance(content, str):
            try:
                parsed = json.loads(content)
                if isinstance(parsed, list):
                    return [r for r in parsed if isinstance(r, dict)]
                if isinstance(parsed, dict):
                    return [parsed]
            except json.JSONDecodeError:
                return []

        # Unknown type → empty list
        return []

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        result = self._loop.run_until_complete(self._session.call_tool(name, arguments=arguments))
        if getattr(result, "isError", False):
            return []

        return [
        json.loads(block.text)
        for block in result.content
        if getattr(block, "text", None)
        ]

    def read_resource(self, uri: str) -> Any:
        result = self._loop.run_until_complete(self._session.read_resource(uri))
        if getattr(result, "isError", False):
            return []

        return json.loads(result.contents[0].text)
        


@contextmanager
def mcp_session():
    global _active_mcp
    with MCPSession() as session:
        _active_mcp = session
        try:
            yield session
        finally:
            _active_mcp = None


def mcp_call(name: str, arguments: dict[str, Any] | None = None) -> list[dict]:
    """
    High-level wrapper for MCP calls: always returns a list of dicts.
    """
    if _active_mcp is None:
        raise RuntimeError("MCP session not active; wrap invoke in mcp_session()")
    
    result = _active_mcp.call_tool(name, arguments or {})
    
    # Ensure final normalization: must be list of dicts
    if not isinstance(result, list):
        return []
    return [r for r in result if isinstance(r, dict)]

def mcp_read_resource(uri: str) -> Any:
    if _active_mcp is None:
        raise RuntimeError("MCP session not active")
    return _active_mcp.read_resource(uri)


# ── State ─────────────────────────────────────────────────────────────────────

class DietPlanState(TypedDict, total=False):
    user_query: str
    dietary_goal: str
    num_days: int
    meal_slots: list[dict]

    conversation_history: list[dict[str, str]]
    turn_count: int
    
    needs_clarification: bool
    clarification_question: str

    is_follow_up: bool
    replace_day: int | None
    replace_meal: str | None

    search_plan: dict[str, Any]
    step_count: int

    meal_plan: list[dict]
    shopping_list: list[str]
    formatted_response: str


# ── LLM helpers ───────────────────────────────────────────────────────────────

def _groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY not set. Add it to .env or run: export GROQ_API_KEY=..."
        )
    return Groq(api_key=api_key)

def _history_text(history: list[dict[str, str]], limit: int = 6) -> str:
    if not history:
        return "(none)"
    lines = []
    for turn in history[-limit:]:
        lines.append(f"{turn.get('role', 'user')}: {turn.get('content', '')}")
    return "\n".join(lines)


# ── Nodes ─────────────────────────────────────────────────────────────────────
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

def extract_user_info(state: DietPlanState) -> dict:
    client = _groq_client()
    history = state.get("conversation_history") or []
    log.debug("→ extract_user_info | query=%r", state.get("user_query"))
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
{state["user_query"]}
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
    new_history = list(history)
    new_history.append({"role": "user", "content": state["user_query"]})
    log.debug("← extract_user_info | goal=%r days=%s follow_up=%s", dietary_goal, num_days)
    return {
        "dietary_goal": dietary_goal,
        "num_days": num_days,
        "is_follow_up": False,
        "replace_day": None,
        "replace_meal": None,
        "conversation_history": new_history,
        "turn_count": state.get("turn_count", 0) + 1,
    }
def extract_follow_up(state: DietPlanState) -> dict:
    """Follow-up requests — regex only, no LLM, preserves goal/days from state."""
    history = state.get("conversation_history") or []
    new_history = list(history)
    new_history.append({"role": "user", "content": state["user_query"]})
    replace_day, replace_meal = _parse_replacement(state["user_query"])
    log.debug("← extract_follow_up | goal=%r days=%s day=%s meal=%s",
              state.get("dietary_goal"), state.get("num_days"), replace_day, replace_meal)
    return {
        "dietary_goal": state.get("dietary_goal", ""),
        "num_days": state.get("num_days", 0),
        "is_follow_up": True,
        "replace_day": replace_day,
        "replace_meal": replace_meal,
        "conversation_history": new_history,
        "turn_count": state.get("turn_count", 0) + 1,
    }
KNOWN_GOALS = {"keto", "vegan", "vegetarian", "low-carb", "high-protein", "mediterranean"}
def check_clarity(state: DietPlanState) -> dict:
    log.debug("→ check_clarity | goal=%r days=%s", state.get("dietary_goal"), state.get("num_days"))
    missing = []
    if not state.get("dietary_goal"):
        missing.append("dietary goal")
    elif state["dietary_goal"].lower().strip() not in KNOWN_GOALS:
        known = ", ".join(sorted(KNOWN_GOALS))
        missing.append(f"a recognized dietary goal (you said '{state['dietary_goal']}'; supported: {known})")
    if not state.get("num_days"):
        missing.append("number of days")

    if missing:
        return {
            "needs_clarification": True,
            "clarification_question": f"Please provide: {', '.join(missing)}.",
        }
    log.debug("← check_clarity | needs_clarification=%s", bool(missing))
    return {
        "needs_clarification": False,
        "clarification_question": "",
    }


def return_clarification(state: DietPlanState) -> dict:
    cq = state.get("clarification_question", "").strip()
    text = f"Before we plan your meals, I need a bit more detail:\n\n{cq}"
    history = list(state.get("conversation_history") or [])
    history.append({"role": "assistant", "content": text[:500]})
    return {"formatted_response": text, "conversation_history": history}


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
    
def pull_ingredients(goal: str) -> dict:
    guidelines: dict = mcp_read_resource("metadata://dietary-guidelines") or {}
    rule = guidelines.get(goal, {})
    seek_ingredients: list[str] = rule.get("seek", [])
    avoid_ingredients: list[str] = rule.get("avoid", [])
    seek_hint = ", ".join(seek_ingredients) if seek_ingredients else ""
    avoid_hint = ", ".join(avoid_ingredients) if avoid_ingredients else ""
    return {"seek": seek_hint,"avoid": avoid_hint}

def plan_searches(state: DietPlanState) -> dict:
    goal = state["dietary_goal"]
    num_days = state["num_days"]
    guidelines: dict = pull_ingredients(goal)
    seek_hint: str = guidelines.get("seek", "")
    avoid_hint: str = guidelines.get("avoid", "")
    MEALS = ["breakfast", "lunch", "dinner"]
    meal_slots = [
        {"day": d, "meal": m}
        for d in range(1, num_days + 1)
        for m in MEALS
    ]
 
    log.debug("→ plan_searches | goal=%r days=%s slots=%d", goal, num_days, len(meal_slots))
    prompt = f"""
You are selecting search keywords for a recipe database.
Dietary goal: {goal}
Fill keywords for these exact slots — do not add or remove any:
{json.dumps(meal_slots, indent=2)}
Ingredients typical for this diet (USE these as keywords):
  seek  → {seek_hint}

Ingredients to avoid for this diet (USE these as exclude_keywords):
  avoid → {avoid_hint}

Rules:
- Pick 2-3 keywords from the SEEK list above per query
- Put relevant items from the AVOID list into exclude_keywords
- Use different seek keywords across slots so meals vary
- ONLY use single ingredient words — never abstract words like "healthy", "protein", "breakfast"
- Each day MUST contain exactly 3 meals: breakfast, lunch, dinner
- You MUST NOT skip any day or meal slot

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
    plan = _llm_meal_search_plan(prompt)
    log.debug("← plan_searches | queries=%d", len(plan.get("queries", [])))
    return {
        "meal_slots": meal_slots,
        "meal_plan": [],
        "search_plan": plan,
        "step_count": len(plan.get("queries", [])),
    }

def plan_replacement(state: DietPlanState) -> dict:
    goal = state["dietary_goal"]
    replace_day = state["replace_day"]
    replace_meal = state["replace_meal"]
    guidelines: dict = pull_ingredients(goal)
    seek_hint = guidelines.get("seek", "")
    avoid_hint = guidelines.get("avoid", "")
    current_recipe = next(
        (
            m["recipe_name"]
            for m in state.get("meal_plan", [])
            if m.get("day") == replace_day
            and m.get("meal") == replace_meal
        ),
        "",
    )
    
    prompt = f"""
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
    plan = _llm_meal_search_plan(prompt)
    return {
        "meal_slots": [{"day": replace_day, "meal": replace_meal}],
        "search_plan": plan,
        "step_count": len(plan.get("queries", [])),
    }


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


def format_response(state: DietPlanState) -> dict:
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

    return {"formatted_response": text}

# ── Routing ───────────────────────────────────────────────────────────────────

def route_after_extract(
    state: DietPlanState,
) -> Literal["extract_follow_up", "check_clarity"]:
    if _parse_replacement(state.get("user_query", "")):
        return "extract_follow_up"
    return "check_clarity"
 
 
def route_after_clarity(
    state: DietPlanState,
) -> Literal["return_clarification", "plan_searches"]:
    if state.get("needs_clarification"):
        return "return_clarification"
    return "plan_searches"


# ── Graph ─────────────────────────────────────────────────────────────────────

def build_graph():
    builder = StateGraph(DietPlanState)
    builder.add_node("extract_user_info", extract_user_info)
    builder.add_node("extract_follow_up", extract_follow_up)
    builder.add_node("check_clarity", check_clarity)
    builder.add_node("return_clarification", return_clarification)
    builder.add_node("plan_searches", plan_searches)
    builder.add_node("plan_replacement", plan_replacement)
    builder.add_node("execute_searches", execute_searches)
    builder.add_node("update_shopping_list", update_shopping_list)
    builder.add_node("format_response", format_response)
 
    builder.add_edge(START, "extract_user_info")
    builder.add_conditional_edges("extract_user_info", route_after_extract)
    builder.add_edge("extract_follow_up", "plan_replacement")
    builder.add_conditional_edges("check_clarity", route_after_clarity)
    builder.add_edge("return_clarification", END)
    builder.add_edge("plan_searches", "execute_searches")
    builder.add_edge("plan_replacement", "execute_searches")
    builder.add_edge("execute_searches", "update_shopping_list")
    builder.add_edge("update_shopping_list", "format_response")
    builder.add_edge("format_response", END)

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)


# ── Helpers ───────────────────────────────────────────────────────────────────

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

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    app = build_graph()
    thread_id = "meal-plan-session"

    with mcp_session():          # one subprocess for the whole conversation
        while True:
            user_input = input("You: ").strip()
            if user_input.lower() in {"exit", "quit", "q"}:
                break

            config = {"configurable": {"thread_id": thread_id}}
            result = app.invoke(make_state(user_input), config)
            print("\nAssistant:", result.get("formatted_response", ""))


if __name__ == "__main__":
    main()

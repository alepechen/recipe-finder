from typing import TypedDict, Any

class DietPlanState(TypedDict, total=False):
    user_query: str
    dietary_goal: str
    num_days: int
    meal_slots: list[dict]
    intent: str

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
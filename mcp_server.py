"""MCP server: recipe_finder and shopping_list_manager tools.

Run standalone: python mcp_server.py  (stdio; normally spawned by the agent)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
from mcp.server.fastmcp import FastMCP

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [MCP] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("mcp_server")
logging.getLogger("mcp").setLevel(logging.WARNING)

mcp = FastMCP("RecipeAssistant")

RECIPES_PATH = Path(__file__).parent / "recipes.csv"
recipes_df = pd.read_csv(RECIPES_PATH)

_shopping_list: set[str] = set()
DIETARY_GUIDELINES = {
    "keto": {
        "seek":  ["egg", "bacon", "butter", "cheese", "chicken", "beef", "salmon", "sour cream", "olive oil", "lamb", "pork"],
        "avoid": ["flour", "pasta", "rice", "potato", "sugar", "milk", "bread", "tortilla", "semolina"]
    },
    "vegan": {
        "seek":  ["tomato", "onion", "garlic", "zucchini", "carrot", "leek", "pea", "pepper", "lemon", "olive oil", "cherry tomato"],
        "avoid": ["chicken", "beef", "pork", "salmon", "lamb", "egg", "milk", "butter", "cheese", "cream", "bacon", "yogurt", "honey"]
    },
    "vegetarian": {
        "seek":  ["egg", "cheese", "milk", "butter", "tomato", "onion", "potato", "carrot", "pepper", "zucchini", "pea", "flour"],
        "avoid": ["chicken", "beef", "pork", "salmon", "bacon", "lamb"]
    },
    "low-carb": {
        "seek":  ["egg", "chicken", "beef", "salmon", "cheese", "butter", "olive oil", "zucchini", "garlic", "lamb", "sour cream"],
        "avoid": ["flour", "pasta", "rice", "potato", "sugar", "bread", "tortilla", "semolina", "dumpling"]
    },
    "high-protein": {
        "seek":  ["chicken", "beef", "egg", "salmon", "pork", "lamb", "cheese", "yogurt"],
        "avoid": []
    },
    "mediterranean": {
        "seek":  ["olive oil", "tomato", "garlic", "lemon", "chicken", "salmon", "zucchini", "feta", "onion", "pepper"],
        "avoid": ["bacon", "butter", "cream", "pork"]
    },
}

@mcp.resource("metadata://dietary-guidelines")
def dietary_guidelines() -> str:
    return json.dumps(DIETARY_GUIDELINES, indent=2)

@mcp.tool(
    name="recipe_finder",
    description=(
        "Search recipes by keyword tokens matched against recipe name and "
        "ingredients. Optionally exclude recipes containing exclude_keywords."
    ),
)
def recipe_finder(keywords, exclude_keywords=None, used_ids=None, limit=1):
    exclude_keywords = exclude_keywords or []   # ← guard None before iterating
    results = [] 
    used_ids = used_ids or set()
    log.debug("recipe_finder called | keywords=%s | exclude=%s", keywords, exclude_keywords)                               # ← initialise before the loop
    for _, row in recipes_df.iterrows():
        recipe_id = int(row["id"])
        if recipe_id in used_ids:  # skip duplicates
            continue
        text = f"{row['name']} {row['ingredients']}".lower()
        if any(e.lower() in text for e in exclude_keywords):
            continue
        if any(k.lower() in text for k in keywords):
            results.append({"id": int(row["id"]), "name": row["name"], "ingredients": row["ingredients"]})
    log.debug("recipe_finder → %d result(s): %s", len(results[:limit]), [r["name"] for r in results[:limit]])
    return results[:limit]


@mcp.tool(
    name="shopping_list_create",
    description="Reset the in-memory shopping list.",
)
def shopping_list_create() -> dict:
    global _shopping_list
    _shopping_list = set()
    return {"status": "created"}


@mcp.tool(
    name="shopping_list_add",
    description="Add ingredients to the shopping list (deduped, case-insensitive).",
)
def shopping_list_add(ingredients: list[str]) -> dict:
    global _shopping_list
    for raw in ingredients:
        item = raw.strip().lower()
        if item:
            _shopping_list.add(item)  
    return {"status":  "added"}


@mcp.tool(
    name="shopping_list_get",
    description="Return the full shopping list.",
)
def shopping_list_get() -> dict:
    return {"items": sorted(_shopping_list)}


if __name__ == "__main__":
    mcp.run(transport="stdio")

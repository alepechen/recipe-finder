# Meal Plan Agent

A proof-of-concept AI agent that generates personalised multi-day meal plans from a dietary goal, builds a shopping list automatically, and handles follow-up requests in the same conversation.

## Overview

The agent accepts a dietary preference and a number of days, reasons over a structured recipe dataset, and produces a complete meal plan with a deduplicated shopping list. It understands natural follow-up requests such as replacing a specific meal, maintaining context across turns without re-asking for information already provided.

## Tech Stack

| Layer           | Technology                                                     |
| --------------- | -------------------------------------------------------------- |
| Agent framework | [LangGraph](https://github.com/langchain-ai/langgraph)         |
| LLM             | Groq                                                           |
| Tool server     | [FastMCP](https://github.com/jlowin/fastmcp) (stdio transport) |
| Recipe data     | CSV dataset via pandas                                         |
| Language        | Python 3.11+                                                   |

## Architecture

The agent follows a **Router → Act → Reply** pattern implemented as a LangGraph state graph.

```
START
  └─► router          ← classifies intent; validates fields; no LLM on follow-ups
        ├─► act_clarify      ─────────────────────────────────► reply ─► END
        ├─► act_new_plan  ─► execute_searches ─► update_shopping_list ─► reply ─► END
        └─► act_replace   ─► execute_searches ─► update_shopping_list ─► reply ─► END
```

**`router`** — determines intent (`new_plan | replace_meal | clarify`) before any LLM call is made. Replacement requests are resolved with regex alone; only new-plan requests trigger an extraction LLM call. Missing or unrecognised fields route to `act_clarify` without touching the MCP server.

**`act_new_plan` / `act_replace`** — each act node owns its own prompt and slot list, but both delegate to a shared `_build_search_plan` helper that pulls dietary guidelines and calls the planning LLM, eliminating duplicated logic.

**`execute_searches`** — calls the `recipe_finder` MCP tool once per meal slot, tracking used IDs to avoid duplicate recipes across the plan.

**`update_shopping_list`** — calls `shopping_list_create` then `shopping_list_add` via MCP to build a deduplicated ingredient list in the server's in-memory store.

**`reply`** — single formatter node for all exit paths; renders either a clarification prompt or the full meal plan with shopping list.

### MCP Server tools

| Tool                   | Description                                                                                                 |
| ---------------------- | ----------------------------------------------------------------------------------------------------------- |
| `recipe_finder`        | Searches the recipe dataset by keyword tokens; supports exclusion keywords and deduplication via `used_ids` |
| `shopping_list_create` | Resets the in-memory shopping list                                                                          |
| `shopping_list_add`    | Appends ingredients (case-insensitive, deduped)                                                             |
| `shopping_list_get`    | Returns the sorted shopping list                                                                            |

Dietary seek/avoid guidelines are exposed as an MCP resource (`metadata://dietary-guidelines`) and consumed by the planning LLM prompt.

## Getting Started

```bash
pip install -r requirements.txt
export GROQ_API_KEY=<your_key>
python main.py
```

The MCP server (`mcp_server.py`) is spawned automatically as a subprocess over stdio.

## Simplifications & Known Limits

- **In-memory shopping list** — the MCP server holds state in a Python `set`; it resets on restart.
- **Single-session memory** — conversation history is stored in `DietPlanState` and is not persisted between process runs.
- **Recipe dataset** — search is keyword-based (substring match); no embeddings or semantic ranking.

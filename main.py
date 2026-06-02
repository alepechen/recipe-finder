
from __future__ import annotations
import logging
from mcp_client import mcp_session
from helpers import make_state
from graph import build_graph

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [AGENT] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("main")
logging.getLogger("httpx").setLevel(logging.WARNING)      # silence HTTP noise
logging.getLogger("langgraph").setLevel(logging.WARNING)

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

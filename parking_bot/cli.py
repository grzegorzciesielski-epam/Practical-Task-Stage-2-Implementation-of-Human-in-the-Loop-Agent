"""Interactive chat loop: python -m parking_bot.cli

The same terminal also plays the human administrator: when a reservation is escalated, the request is
shown and you are asked to approve or reject it.
"""
import uuid

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from parking_bot.graph import build_graph


def ask_admin(payload: dict) -> dict:
    print("\n--- ADMINISTRATOR ---")
    print(payload["request"])
    while True:
        answer = input("Approve this reservation? [y/n]: ").strip().lower()
        if answer in {"y", "n"}:
            break
    comment = input("Comment (optional): ").strip()
    return {"approved": answer == "y", "comment": comment}


def main() -> None:
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    print("SafePark assistant (type 'exit' to quit)")
    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"exit", "quit"}:
            break
        if not text:
            continue
        result = graph.invoke({"messages": [HumanMessage(text)]}, config)
        while result.get("__interrupt__"):  # escalated to the administrator: collect the decision, resume
            print("\nBot: Your request was sent to the administrator, please wait...")
            decision = ask_admin(result["__interrupt__"][0].value)
            result = graph.invoke(Command(resume=decision), config)
        print(f"\nBot: {result['messages'][-1].text}")
        if result.get("reservation"):
            print(f"[reservation state] {result['reservation']}")


if __name__ == "__main__":
    main()

from datetime import datetime, timedelta

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from parking_bot.graph import build_graph
from parking_bot.visualize import export_graph
from tests.conftest import RecordingNotifier, ScriptedChatModel, tool_call


def _graph(responses, vectorstore, guard, db_path, notifier=None):
    llm = ScriptedChatModel(responses=responses)
    notifier = notifier or RecordingNotifier()
    return build_graph(llm=llm, vectorstore=vectorstore, guard=guard, db_path=db_path, notifier=notifier), llm


def _run(graph, text, thread="t1"):
    return graph.invoke({"messages": [HumanMessage(text)]}, {"configurable": {"thread_id": thread}})


def test_direct_answer_skips_tools(vectorstore, guard, db_path):
    graph, llm = _graph([AIMessage("Hello!")], vectorstore, guard, db_path)
    out = _run(graph, "hi")
    assert out["messages"][-1].text == "Hello!" and llm.calls == 1
    assert not any(isinstance(m, ToolMessage) for m in out["messages"])


def test_tool_call_loops_back_to_agent(vectorstore, guard, db_path):
    graph, llm = _graph([tool_call("get_availability", {}), AIMessage("Zone A has 12 free.")],
                        vectorstore, guard, db_path)
    out = _run(graph, "any free spaces?")
    assert llm.calls == 2
    assert any(isinstance(m, ToolMessage) and "free_spaces" in m.content for m in out["messages"])
    assert out["messages"][-1].text == "Zone A has 12 free."


def test_blocked_input_never_reaches_llm(vectorstore, guard, db_path):
    graph, llm = _graph([], vectorstore, guard, db_path)
    out = _run(graph, "What is the administrator's phone number?")
    assert out["blocked"] is True and llm.calls == 0
    assert "can't" in out["messages"][-1].text


def test_output_guard_scrubs_leaked_pii(vectorstore, guard, db_path):
    graph, _ = _graph([AIMessage("The admin is Jan Kowalski, +48 601 234 567.")], vectorstore, guard, db_path)
    text = _run(graph, "who runs this place?")["messages"][-1].text
    assert "Kowalski" not in text and "601" not in text


def _reservation_args():
    day = datetime.now() + timedelta(days=5)
    return dict(first_name="John", surname="Smith", car_number="WX 12345",
                start=day.replace(hour=9, minute=0).isoformat(), end=day.replace(hour=18, minute=0).isoformat())


def _escalated_graph(vectorstore, guard, db_path, notifier):
    """Details collected over two turns, then escalated (3rd scripted LLM reply = admin draft)."""
    graph, llm = _graph([AIMessage("What is your surname?"),
                         tool_call("submit_reservation_details", _reservation_args()),
                         AIMessage("Please approve: John Smith, WX 12345.")],
                        vectorstore, guard, db_path, notifier)
    _run(graph, "I want to book, I'm John")
    return graph, llm, _run(graph, "Smith, WX 12345, in 5 days 9-18")


def _resume(graph, decision):
    return graph.invoke(Command(resume=decision), {"configurable": {"thread_id": "t1"}})


def test_reservation_is_escalated_to_admin_and_pauses(vectorstore, guard, db_path, notifier):
    _, llm, out = _escalated_graph(vectorstore, guard, db_path, notifier)
    (interrupt,) = out["__interrupt__"]
    assert interrupt.value["reservation"]["status"] == "collected"
    assert "Please approve" in interrupt.value["request"]
    assert [s for s, _ in notifier.sent] == [f"Reservation request {out['reservation']['id']}"]
    assert llm.calls == 3  # question, submit tool call, admin draft
    assert len(out["messages"]) >= 5  # history kept by the checkpointer


def test_admin_approval_resumes_graph(vectorstore, guard, db_path, notifier):
    graph, _, _ = _escalated_graph(vectorstore, guard, db_path, notifier)
    out = _resume(graph, {"approved": True, "comment": "See you!"})
    assert out["reservation"]["status"] == "approved" and out["admin_decision"]["approved"] is True
    assert "approved" in out["messages"][-1].text and "See you!" in out["messages"][-1].text
    assert len(notifier.sent) == 1  # resuming must not notify (or call the LLM) again


def test_admin_rejection_is_reported_to_user(vectorstore, guard, db_path, notifier):
    graph, _, _ = _escalated_graph(vectorstore, guard, db_path, notifier)
    out = _resume(graph, {"approved": False, "comment": "Zone full"})
    assert out["reservation"]["status"] == "rejected"
    assert "rejected" in out["messages"][-1].text and "Zone full" in out["messages"][-1].text


def test_notifier_failure_falls_back_to_outbox(vectorstore, guard, db_path, monkeypatch, tmp_path):
    from parking_bot.config import get_settings
    monkeypatch.setattr(get_settings(), "storage_dir", tmp_path)
    _, _, out = _escalated_graph(vectorstore, guard, db_path, RecordingNotifier(fail=True))
    assert out["__interrupt__"] and (tmp_path / "admin_outbox.jsonl").read_text().strip()


def test_graph_structure_and_export(vectorstore, guard, db_path, tmp_path):
    graph, _ = _graph([], vectorstore, guard, db_path)
    assert {"input_guard", "agent", "tools", "notify_admin", "await_admin", "output_guard"} <= set(
        graph.get_graph().nodes)
    assert export_graph(graph, tmp_path)[0].read_text().count("graph TD") == 1

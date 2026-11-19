import json
import smtplib

from langchain_core.messages import AIMessage

from parking_bot import admin
from parking_bot.config import Settings
from tests.conftest import ScriptedChatModel

RES = {"id": "ab12cd34", "first_name": "John", "surname": "Smith", "car_number": "WX 12345",
       "start": "2026-12-01T09:00", "end": "2026-12-01T18:00", "status": "collected"}


def test_draft_request_runs_admin_llm_chain():
    llm = ScriptedChatModel(responses=[AIMessage("Please APPROVE or REJECT.")])
    text = admin.draft_request(admin.build_admin_chain(llm), RES, [{"zone": "A", "free_spaces": 12}])
    assert text == "Please APPROVE or REJECT."
    assert llm.calls == 1


def test_prompt_contains_reservation_details():
    messages = admin.ADMIN_PROMPT.format_messages(reservation=json.dumps(RES), availability="[]")
    assert "WX 12345" in messages[-1].content and "ab12cd34" in messages[-1].content


def test_email_notifier_sends_message(monkeypatch):
    sent = {}

    class FakeSMTP:
        def __init__(self, host, port, timeout=None):
            sent["server"] = (host, port)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def starttls(self):
            sent["tls"] = True

        def login(self, user, password):
            sent["login"] = user

        def send_message(self, msg):
            sent["msg"] = msg

    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    admin.EmailNotifier("localhost", 1025, "bot@x.test", "admin@x.test", "u", "p", True).send("Subj", "Body text")
    msg = sent["msg"]
    assert sent["server"] == ("localhost", 1025) and sent["tls"] and sent["login"] == "u"
    assert (msg["To"], msg["From"], msg["Subject"]) == ("admin@x.test", "bot@x.test", "Subj")
    assert "Body text" in msg.get_content()


def test_outbox_notifier_appends_json_lines(tmp_path):
    path = tmp_path / "sub" / "outbox.jsonl"
    notifier = admin.OutboxNotifier(path)
    notifier.send("S1", "B1")
    notifier.send("S2", "B2")
    assert [json.loads(line)["subject"] for line in path.read_text().splitlines()] == ["S1", "S2"]


def test_build_notifier_chooses_transport_from_settings(tmp_path):
    assert isinstance(admin.build_notifier(Settings(_env_file=None, storage_dir=tmp_path)), admin.OutboxNotifier)
    email = admin.build_notifier(Settings(_env_file=None, smtp_host="localhost", admin_email="a@x.test"))
    assert isinstance(email, admin.EmailNotifier) and email.recipient == "a@x.test"


def test_decision_message_approved_and_rejected():
    ok = admin.decision_message(RES, {"approved": True, "comment": ""})
    no = admin.decision_message(RES, {"approved": False, "comment": "Zone full"})
    assert "approved" in ok and "ab12cd34" in ok
    assert "rejected" in no and "Zone full" in no

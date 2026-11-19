"""Second agent: drafts reservation requests for the human administrator and delivers them.

The request goes out through a `Notifier` (email over SMTP, or a local outbox file when SMTP is not
configured). The administrator's answer comes back through the LangGraph `interrupt()` in graph.py.
"""
import json
import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from parking_bot.config import Settings

ADMIN_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the reservation assistant of SafePark Central writing to the parking administrator. "
     "Write a short, plain-text message asking them to approve or reject the reservation below. "
     "State all reservation details, mention whether the zones have free spaces, and say they can "
     "answer APPROVE or REJECT (with an optional comment). Do not write a subject line. Use only the facts provided."),
    ("human", "Reservation:\n{reservation}\n\nCurrent availability:\n{availability}"),
])


class Notifier(Protocol):
    def send(self, subject: str, body: str) -> None: ...


class EmailNotifier:
    """Sends the request to the administrator's mailbox via SMTP (stdlib only)."""

    def __init__(self, host: str, port: int, sender: str, recipient: str,
                 user: str = "", password: str = "", starttls: bool = False):
        self.host, self.port, self.sender, self.recipient = host, port, sender, recipient
        self.user, self.password, self.starttls = user, password, starttls

    def send(self, subject: str, body: str) -> None:
        msg = EmailMessage()
        msg["Subject"], msg["From"], msg["To"] = subject, self.sender, self.recipient
        msg.set_content(body)
        with smtplib.SMTP(self.host, self.port, timeout=10) as smtp:
            if self.starttls:
                smtp.starttls()
            if self.user:
                smtp.login(self.user, self.password)
            smtp.send_message(msg)


class OutboxNotifier:
    """Fallback transport: appends each request as a JSON line to a local file."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def send(self, subject: str, body: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"subject": subject, "body": body}) + "\n")


def build_notifier(settings: Settings) -> Notifier:
    if settings.smtp_host:
        return EmailNotifier(settings.smtp_host, settings.smtp_port, settings.sender_email,
                             settings.admin_email, settings.smtp_user, settings.smtp_password,
                             settings.smtp_starttls)
    return OutboxNotifier(settings.admin_outbox_path)


def build_admin_chain(llm: BaseChatModel):
    """LCEL chain: prompt -> chat model -> plain text."""
    return ADMIN_PROMPT | llm | StrOutputParser()


def draft_request(chain, reservation: dict, availability: list[dict]) -> str:
    return chain.invoke({
        "reservation": json.dumps(reservation, indent=2),
        "availability": json.dumps(availability),
    })


def decision_message(reservation: dict, decision: dict) -> str:
    """Deterministic reply shown to the customer once the administrator has answered."""
    comment = (decision.get("comment") or "").strip()
    extra = f" Administrator's comment: {comment}" if comment else ""
    if decision.get("approved"):
        return (f"Good news, {reservation['first_name']}! Your reservation {reservation['id']} for car "
                f"{reservation['car_number']} ({reservation['start']} to {reservation['end']}) "
                f"has been approved.{extra}")
    return (f"Sorry, {reservation['first_name']}, your reservation {reservation['id']} was rejected by the "
            f"administrator.{extra} You are welcome to submit a new request with a different period.")

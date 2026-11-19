"""LLM-callable tools: static RAG search, dynamic SQL lookups, reservation capture."""
import json
import re
import uuid
from datetime import datetime, timedelta
from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.types import Command
from pydantic import BaseModel, ValidationError, field_validator, model_validator

from parking_bot import db
from parking_bot.vectorstore import ParkingVectorStore

MAX_ADVANCE_DAYS = 90  # see booking_process.md
PLATE_RE =re.compile(r"^[A-Z0-9][A-Z0-9 \-]{2,10}[A-Z0-9]$")


class ReservationDetails(BaseModel):
    first_name: str
    surname: str
    car_number: str
    start: datetime
    end: datetime

    @field_validator("first_name", "surname")
    @classmethod
    def _name(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 2 or not re.fullmatch(r"[^\W\d_]+(?:[ '\-][^\W\d_]+)*", v):
            raise ValueError("must contain letters only (at least 2)")
        return v.title()

    @field_validator("car_number")
    @classmethod
    def _plate(cls, v: str) -> str:
        v = re.sub(r"\s+", " ", v.strip().upper())
        if not PLATE_RE.match(v) or not re.search(r"\d", v) or not re.search(r"[A-Z]", v):
            raise ValueError("must be 4-12 letters/digits, e.g. 'WX 12345'")
        return v

    @model_validator(mode="after")
    def _period(self):
        if self.start.tzinfo or self.end.tzinfo:
            raise ValueError("use local time without a timezone, e.g. 2026-12-01T09:00")
        if self.start >= self.end:
            raise ValueError("start must be earlier than end")
        now = datetime.now()
        if self.start < now:
            raise ValueError("start must be in the future")
        if self.start > now + timedelta(days=MAX_ADVANCE_DAYS):
            raise ValueError(f"reservations can be made at most {MAX_ADVANCE_DAYS} days in advance")
        return self


def build_tools(vectorstore: ParkingVectorStore, db_path=None) -> list:
    """Create the tool list, bound to a vector store instance."""

    @tool
    def search_parking_info(query: str) -> str:
        """Search static parking knowledge: general info, services, location, directions,
        zones, accessibility, rules, cancellation policy and the booking process."""
        docs = vectorstore.search(query)
        if not docs:
            return "No relevant information found."
        return "\n\n".join(f"[{d.metadata['chunk_id']}]\n{d.page_content}" for d in docs)

    @tool
    def get_availability() -> str:
        """Get the current number of free parking spaces per zone (live data)."""
        return json.dumps(db.get_availability(db_path))

    @tool
    def get_prices(vehicle_type: str = "") -> str:
        """Get parking prices in EUR per hour/day/week. Optional vehicle_type: 'car' or 'motorcycle'."""
        return json.dumps(db.get_prices(vehicle_type or None, db_path))

    @tool
    def get_working_hours() -> str:
        """Get the facility's opening hours for each day of the week."""
        return json.dumps(db.get_working_hours(db_path))

    @tool
    def submit_reservation_details(
        first_name: str, surname: str, car_number: str, start: str, end: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command:
        """Submit reservation details ONLY after the user has provided ALL of: first name,
        surname, car registration number, and reservation start and end (ISO 8601, e.g.
        2026-12-01T09:00). Never guess missing values - ask the user first."""
        try:
            details = ReservationDetails(
                first_name=first_name, surname=surname, car_number=car_number, start=start, end=end)
        except ValidationError as exc:
            problems = "; ".join(f"{e['loc'][0] if e['loc'] else 'period'}: {e['msg']}" for e in exc.errors())
            return Command(update={"messages": [ToolMessage(
                f"Invalid reservation details ({problems}). Ask the user to correct them.",
                tool_call_id=tool_call_id)]})
        record = {
            "id": uuid.uuid4().hex[:8],
            "first_name": details.first_name, "surname": details.surname,
            "car_number": details.car_number,
            "start": details.start.isoformat(timespec="minutes"),
            "end": details.end.isoformat(timespec="minutes"),
            "status": "collected",
        }
        return Command(update={
            "reservation": record,
            "messages": [ToolMessage(
                "Reservation details recorded and pending administrator review: "
                + json.dumps(record), tool_call_id=tool_call_id)],
        })

    return [search_parking_info, get_availability, get_prices, get_working_hours,
            submit_reservation_details]

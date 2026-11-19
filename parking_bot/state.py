"""Graph state schema."""
from typing import Annotated, Optional

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class ChatState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    # Validated reservation details collected from the user (None until complete).
    reservation: Optional[dict]
    # Text of the request sent to the administrator, and their answer {"approved": bool, "comment": str}.
    admin_request: Optional[str]
    admin_decision: Optional[dict]
    # True when the input guard refused the user's message.
    blocked: bool

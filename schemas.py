from pydantic import BaseModel, Field
from typing import Literal

class Ticket(BaseModel):
    raw_text: str
    customer_sentiment: Literal['angry','happy','satisfactory','frustrated','general']
    key_entities: list[str] = Field(default_factory=list)

#State for the graph
class TicketState(BaseModel):
    """The full graph state — passed between all nodes."""
    ticket: Ticket | None = None
    
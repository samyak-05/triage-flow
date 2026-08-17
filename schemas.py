from pydantic import BaseModel, Field
from typing import Literal

class Ticket(BaseModel):
    raw_text: str
    is_support_issue : bool = True
    customer_sentiment: Literal['angry','happy','satisfactory','frustrated','general']
    key_entities: list[str] = Field(default_factory=list)

class Classification(BaseModel):
    category: Literal["billing", "technical", "refund", "account", "other"]
    urgency: Literal["low", "medium", "high"]
    confidence_score: float = Field(ge=0.0, le=1.0)

class Retrieval(BaseModel):
    snippets : list[str] = Field(default_factory=list)
    source_docs : list[str] = Field(default_factory=list)

class Response(BaseModel):
    reply : str
    context_used : bool = False

class FinalStatus(BaseModel):
    status : Literal['pending', 'resolved','escalated']
    reason : str | None = None
    reply : str | None = None
    
#State for the graph
class TicketState(BaseModel):
    """The full graph state — passed between all nodes."""
    ticket: Ticket | None = None
    classification : Classification | None = None
    retrieval : Retrieval | None = None
    response : Response | None = None
    status : FinalStatus | None = None
    chat_history: list[str] = Field(default_factory=list)
    
    
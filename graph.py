import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from schemas import TicketState, Ticket

load_dotenv()

# llm
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2)

# Intake Node
def intake_node(state: TicketState) -> dict:
    """Takes customer feedback as input, analyzes tone, and extracts key entities."""

    INTAKE_PROMPT = """You are a ticket intake analyst. Given a raw customer message (feedback, complaint, or support request), you must:
        1. Determine the customer's sentiment. Choose exactly one of: "angry", "frustrated", "neutral", "happy", "satisfactory".
        2. Extract key entities mentioned in the message — specific nouns like order numbers, product names, issue types, dates, or amounts — that downstream nodes will need to classify and resolve the ticket.

        Respond ONLY with a valid JSON object in this exact format, with no additional text, explanation, or markdown formatting:

        {
            "customer_sentiment": "<one of: angry, frustrated, neutral, happy, satisfactory>",
            "key_entities": ["<entity1>", "<entity2>", ...]
        }
    """
    raw_text = state.ticket.raw_text

    response = llm.invoke(
        [
            {"role": "system", "content": INTAKE_PROMPT},
            {"role": "user", "content": raw_text},
        ]
    )

    raw_output = response.content.strip()

    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError:
        parsed = {"customer_sentiment": "neutral", "key_entities": []}

    updated_ticket = Ticket(
        raw_text=raw_text,
        customer_sentiment=parsed.get("customer_sentiment", "neutral"),
        key_entities=parsed.get("key_entities", []),
    )

    return {"ticket": updated_ticket}


initial_state = TicketState(
    ticket=Ticket(
        raw_text="I've been trying to update my billing address on the portal for the past hour, but it keeps giving me Error Code 502. My monthly charge of $49.99 goes through tomorrow and I don't want it billed to my old card.",
        customer_sentiment="general",  # placeholder, intake_node will overwrite this
        key_entities=[],
    )
)

result = intake_node(initial_state)

print("\nSentiment:", result["ticket"].customer_sentiment)
print("Key entities:", result["ticket"].key_entities)
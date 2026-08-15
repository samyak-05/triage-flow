import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from schemas import TicketState, Ticket, Classification, Retrieval, Response, FinalStatus
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# llm
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2)

# Intake Node
def intake_node(state: TicketState) -> dict:
    """Takes customer feedback as input, analyzes tone, and extracts key entities."""

    INTAKE_PROMPT = """You are a ticket intake analyst. Given a raw customer message (feedback, complaint, or support request), you must:
        1. Determine the customer's sentiment. Choose exactly one of: "angry", "frustrated", "general", "happy", "satisfactory".
        2. Extract key entities mentioned in the message — specific nouns like order numbers, product names, issue types, dates, or amounts — that downstream nodes will need to classify and resolve the ticket.

        Respond ONLY with a valid JSON object in this exact format, with no additional text, explanation, or markdown formatting:

        {
            "customer_sentiment": "<one of: angry, frustrated, general, happy, satisfactory>",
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
        parsed = {"customer_sentiment": "general", "key_entities": []}

    updated_ticket = Ticket(
        raw_text=raw_text,
        customer_sentiment=parsed.get("customer_sentiment", "general"),
        key_entities=parsed.get("key_entities", []),
    )

    return {"ticket": updated_ticket}

#Classifier Node
def classifier_node(state : TicketState) -> dict:
    """Its main task is to process the Ticket to form opinion on category of raised issue and its urgency."""

    CLASSIFIER_PROMPT = """You are an expert support ticket classifier. Given a customer ticket, its sentiment, and its extracted key entities, you must:
            1. Classify the issue into exactly one category: "billing", "technical", "refund", "account", "other".
            2. Determine the urgency of the ticket: "low", "medium", "high".
            3. Give a confidence score between 0.0 and 1.0 indicating how certain you are about this classification. Be honest — use lower scores (below 0.7) when the ticket is ambiguous, vague, or could fit multiple categories.
            Respond ONLY with a valid JSON object in this exact format, with no additional text, explanation, or markdown formatting:
        {
            "category": "<one of: billing, technical, refund, account, other>",
            "urgency": "<one of: low, medium, high>",
            "confidence_score": <float between 0.0 and 1.0>
        }
    """

    raw_ticket = state.ticket.raw_text
    sentiment = state.ticket.customer_sentiment
    key_entities = state.ticket.key_entities

    user_message = (
        f"Here is the ticket {raw_ticket}\n"
        f"Extracted sentiment: {sentiment}\n"
        f"List of key entities: {key_entities}\n"
    )

    response = llm.invoke([
        {"role": "system", "content": CLASSIFIER_PROMPT},
        {"role": "user", "content": user_message},
    ])

    output = response.content.strip()

    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        parsed = {"urgency": "medium", "category": " ", "confidence_score" : 0.5}

    updated_classification = Classification(
        category = parsed.get("category", "other"),
        urgency = parsed.get("urgency", "medium"),
        confidence_score= parsed.get("confidence_score", 0.5)
    )

    return {"classification" : updated_classification}

#Retrieval Node
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(
    collection_name="policy_knowledge_base",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)


def retrieval_node(state: TicketState) -> dict:
    """Retrieves relevant policy snippets from the vector store based on the
    ticket's category and key entities."""

    key_entities = state.ticket.key_entities
    category = state.classification.category

    search_query = f"{category} " + " ".join(key_entities)

    results = vectorstore.similarity_search(search_query, k=3)

    snippets = [doc.page_content for doc in results]
    source_docs = [doc.metadata.get("source", "unknown") for doc in results]

    context = Retrieval(snippets=snippets, source_docs=source_docs)
    return {"retrieval": context}

def draft_response_node(state : TicketState) -> dict:
    sentiment = state.ticket.customer_sentiment
    raw_text = state.ticket.raw_text
    snippets = state.retrieval.snippets
    category = state.classification.category

    RESPONSE_PROMPT = """You are a customer support agent writing a reply directly to a customer.

        You will be given the customer's original message, their sentiment, the issue category, and 
        relevant excerpts from our official policy documents. You must:

        1. Base your reply strictly on the provided policy context — do not invent policy details, 
           timelines, or amounts that are not supported by the context.
        2. Match your tone to the customer's sentiment — be extra empathetic and acknowledge their 
           frustration if they are angry or frustrated, and keep a warm, professional tone otherwise.
        3. Be concise and clear — state the resolution or next steps plainly, without unnecessary jargon.
        4. If the provided policy context does not fully address the customer's specific situation, 
           do not guess — instead, acknowledge the issue and let the customer know a specialist will 
           follow up with them directly.

        Respond ONLY with a valid JSON object in this exact format, with no additional text, 
        explanation, or markdown formatting:

        {
            "reply_text": "<the full customer-facing reply>",
            "cites_policy": <true if the reply is grounded in the provided policy context, false if the context was insufficient>
        }
    """

    user_message = (
        f"Customer's original message:\n{raw_text}\n\n"
        f"Customer sentiment: {sentiment}\n"
        f"Issue category: {category}\n\n"
        f"Relevant policy context (use this to ground your reply):\n"
        + "\n---\n".join(snippets)
    )

    response = llm.invoke([
            {"role": "system", "content": RESPONSE_PROMPT},
            {"role": "user", "content": user_message},
    ])

    raw_output = response.content.strip()

    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError:
        parsed = {"reply_text": "Something went wrong, a specialist will follow up shortly.", "cites_policy": False}

    updatedResponse = Response(
        reply=parsed.get("reply_text", "A specialist will follow up shortly."),
        context_used=parsed.get("cites_policy", False),
    )

    return {"response" : updatedResponse}

#Router Function

def router_function(state : TicketState) -> str:
    sentiment = state.ticket.customer_sentiment
    confidence_score = state.classification.confidence_score
    category = state.classification.category

    if sentiment in ['angry', 'frustrated']: 
        return "escalate"
    elif confidence_score < 0.7:
        return "escalate"
    elif category == "account" and confidence_score < 0.85:
       return "escalate"
    else: 
        return "resolve"

#Escalation Node
def escalation_node(state: TicketState) -> dict:
    """Escalates the current ticket for human processing and informs the customer."""

    sentiment = state.ticket.customer_sentiment
    confidence_score = state.classification.confidence_score
    category = state.classification.category

    REASON_PROMPT = """A support ticket is being escalated to a human agent instead of being 
    auto-resolved. Given the ticket's sentiment, classification confidence, and category, you must:

    1. Write a short, genuine internal reason explaining why this ticket was escalated 
       (e.g. low confidence in classification, customer frustration, sensitive category) — 
       this is for the human agent who will handle the ticket, not the customer.
    2. Draft a brief, warm, professional message to the customer letting them know their 
       request has been forwarded to a specialist who will follow up soon. Do not make 
       promises about specific timelines unless typical for support escalations.

    Respond ONLY with a valid JSON object in this exact format, with no additional text, 
    explanation, or markdown formatting:

    {
        "escalation_reason": "<short internal reason, for the human agent>",
        "customer_message": "<the message to send to the customer>"
    }
    """

    user_message = (
        f"Sentiment: {sentiment}\n"
        f"Confidence score: {confidence_score}\n"
        f"Category: {category}\n"
    )

    response = llm.invoke([
        {"role": "system", "content": REASON_PROMPT},
        {"role": "user", "content": user_message},
    ])

    raw_output = response.content.strip()

    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError:
        parsed = {
            "escalation_reason": "Escalated due to low confidence or customer sentiment.",
            "customer_message": "Thank you for reaching out. Your request has been forwarded to a specialist who will follow up with you shortly.",
        }

    final_status = FinalStatus(
        status="escalated",
        reason=parsed.get("escalation_reason", "Escalated for human review."),
        reply=parsed.get("customer_message", "Your request has been forwarded to a specialist."),
    )

    return {"status": final_status}

#Resolve Node
def resolution_node(state: TicketState) -> dict:
    """Finalizes an auto-resolved ticket by generating a polished final reply to send to the customer."""

    raw_text = state.ticket.raw_text
    draft_reply = state.response.reply
    category = state.classification.category

    RESOLUTION_PROMPT = """A draft customer support reply has already been written and approved 
    for auto-resolution (no human review needed). Your job is to finalize this reply — polish the 
    wording, make sure it sounds warm and professional, and confirm it clearly closes out the 
    customer's issue. Do not change any policy details, amounts, or timelines mentioned in the draft.

    Respond ONLY with a valid JSON object in this exact format, with no additional text, 
    explanation, or markdown formatting:

    {
        "final_reply": "<the polished final reply to send to the customer>"
    }
    """

    user_message = (
        f"Original customer message: {raw_text}\n"
        f"Issue category: {category}\n"
        f"Draft reply to finalize:\n{draft_reply}"
    )

    response = llm.invoke([
        {"role": "system", "content": RESOLUTION_PROMPT},
        {"role": "user", "content": user_message},
    ])

    raw_output = response.content.strip()

    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError:
        parsed = {"final_reply": draft_reply}

    final_status = FinalStatus(
        status="resolved",
        reason=None,
        reply=parsed.get("final_reply", draft_reply),
    )

    return {"status": final_status}

builder = StateGraph(TicketState)

builder.add_node("intake", intake_node)
builder.add_node("classifier", classifier_node)
builder.add_node("retrieval", retrieval_node)
builder.add_node("draft_response", draft_response_node)
builder.add_node("escalation", escalation_node)
builder.add_node("resolution", resolution_node)

builder.add_edge(START, "intake")
builder.add_edge("intake", "classifier")
builder.add_edge("classifier", "retrieval")
builder.add_edge("retrieval", "draft_response")

builder.add_conditional_edges(
    "draft_response",
    router_function,
    {
        "escalate": "escalation",
        "resolve": "resolution",
    },
)

builder.add_edge("escalation", END)
builder.add_edge("resolution", END)


graph = builder.compile()
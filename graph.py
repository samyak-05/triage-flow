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

# ---------------- Intake Node ----------------
def intake_node(state: TicketState) -> dict:
    """Takes customer feedback as input, determines if it's a real support issue,
    analyzes tone, and extracts key entities. Uses recent chat history for context."""

    INTAKE_PROMPT = """You are a ticket intake analyst. You may be given recent conversation 
        history for context — use it to understand follow-up messages that refer back to 
        something said earlier (e.g. "I want the refund" after discussing a specific product, 
        or "what did I ask for" referring to an earlier message). A follow-up tied to a real 
        issue discussed earlier is still a real support issue, not small talk. Only classify 
        as small talk if the ENTIRE conversation so far has had no real issue at all (e.g. 
        greetings, thanks, or purely personal chit-chat with nothing to resolve).

        First, determine if the LATEST message is an actual customer support issue (a 
        complaint, question, request, or follow-up needing action) or just casual 
        conversation/small talk/greeting with no real issue involved anywhere in the 
        conversation.

        If it is casual conversation with no real issue, set "is_support_issue" to false.
        Otherwise set it to true. When extracting key entities, pull relevant entities from 
        BOTH the latest message and the conversation history if the latest message is a 
        follow-up (e.g. if history mentions "condoms" and the latest message says "I want 
        the refund", include "condoms" as a key entity).

        Respond ONLY with valid JSON:
        {
            "is_support_issue": <true or false>,
            "customer_sentiment": "<one of: angry, frustrated, general, happy, satisfactory>",
            "key_entities": ["<entity1>", ...]
        }
    """
    raw_text = state.ticket.raw_text
    history = "\n".join(state.chat_history)

    user_message = f"Recent conversation:\n{history}\n\nLatest message: {raw_text}" if history else raw_text

    response = llm.invoke([
        {"role": "system", "content": INTAKE_PROMPT},
        {"role": "user", "content": user_message},
    ])

    raw_output = response.content.strip()

    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError:
        parsed = {"is_support_issue": True, "customer_sentiment": "general", "key_entities": []}

    updated_ticket = Ticket(
        raw_text=raw_text,
        is_support_issue=parsed.get("is_support_issue", True),
        customer_sentiment=parsed.get("customer_sentiment", "general"),
        key_entities=parsed.get("key_entities", []),
    )

    # chat_history passes through unchanged - this node only updates 'ticket'
    return {"ticket": updated_ticket}


# ---------------- Route after intake ----------------
def route_after_intake(state: TicketState) -> str:
    """Decides whether to run the full triage pipeline or take the small-talk shortcut."""
    if state.ticket.is_support_issue:
        return "real_issue"
    else:
        return "small_talk"


# ---------------- Small Talk Node ----------------
def small_talk_node(state: TicketState) -> dict:
    """Responds directly to casual conversation without running the full triage pipeline.
    Uses chat history so it can naturally reference things said earlier (e.g. the customer's name)."""

    raw_text = state.ticket.raw_text
    history = "\n".join(state.chat_history)

    SMALL_TALK_PROMPT = """The customer sent a casual message that isn't a real support 
    issue (a greeting, small talk, or similar). You may be given recent conversation 
    history — use it to answer naturally if the customer references something said 
    earlier (like their name or something they mentioned before). Write a brief, warm, 
    friendly reply, 1-2 sentences.

    Respond ONLY with valid JSON:
    {
        "reply_text": "<the friendly reply>"
    }
    """

    user_message = f"Recent conversation:\n{history}\n\nLatest message: {raw_text}" if history else raw_text

    response = llm.invoke([
        {"role": "system", "content": SMALL_TALK_PROMPT},
        {"role": "user", "content": user_message},
    ])

    raw_output = response.content.strip()

    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError:
        parsed = {"reply_text": "Hi there! How can I help you today?"}

    final_status = FinalStatus(
        status="resolved",
        reason=None,
        reply=parsed.get("reply_text", "Hi there! How can I help you today?"),
    )

    return {"status": final_status}


# ---------------- Classifier Node ----------------
def classifier_node(state: TicketState) -> dict:
    """Classifies the ticket into a category, urgency, and confidence score.
    Uses chat history so follow-up messages are tied to the original issue."""

    CLASSIFIER_PROMPT = """You are an expert support ticket classifier. You may be given 
            recent conversation history for context — use it to correctly classify follow-up 
            messages. For example, if the history discusses a defective product and the latest 
            message just says "I want the refund", classify based on the FULL context (product 
            + refund request), not just the short latest message in isolation.

            Given the ticket, its sentiment, extracted key entities, and any conversation 
            history, you must:
            1. Classify the issue into exactly one category: "billing", "technical", "refund", "account", "other".
            2. Determine the urgency of the ticket: "low", "medium", "high".
            3. Give a confidence score between 0.0 and 1.0 indicating how certain you are about this classification. Be honest — use lower scores (below 0.7) when the ticket is ambiguous, vague, or could fit multiple categories, EVEN AFTER considering conversation history.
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
    history = "\n".join(state.chat_history)

    user_message = (
        f"Recent conversation:\n{history}\n\n" if history else ""
    ) + (
        f"Latest ticket message: {raw_ticket}\n"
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
        parsed = {"urgency": "medium", "category": "other", "confidence_score": 0.5}

    updated_classification = Classification(
        category=parsed.get("category", "other"),
        urgency=parsed.get("urgency", "medium"),
        confidence_score=parsed.get("confidence_score", 0.5),
    )

    return {"classification": updated_classification}


# ---------------- Retrieval Node ----------------
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(
    collection_name="policy_knowledge_base",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)


def retrieval_node(state: TicketState) -> dict:
    """Retrieves relevant policy snippets from the vector store based on the
    ticket's category and key entities. Benefits indirectly from chat_history
    since key_entities (from intake_node) already incorporate history context."""

    key_entities = state.ticket.key_entities
    category = state.classification.category

    search_query = f"{category} " + " ".join(key_entities)

    results = vectorstore.similarity_search(search_query, k=3)

    snippets = [doc.page_content for doc in results]
    source_docs = [doc.metadata.get("source", "unknown") for doc in results]

    context = Retrieval(snippets=snippets, source_docs=source_docs)
    return {"retrieval": context}


# ---------------- Draft Response Node ----------------
def draft_response_node(state: TicketState) -> dict:
    """Generates a customer-facing reply grounded in retrieved policy context and
    aware of conversation history, so it can answer follow-ups and meta-questions
    like 'what did I ask for' correctly."""

    sentiment = state.ticket.customer_sentiment
    raw_text = state.ticket.raw_text
    snippets = state.retrieval.snippets
    category = state.classification.category
    history = "\n".join(state.chat_history)

    RESPONSE_PROMPT = """You are a customer support agent writing a reply directly to a customer.

        You will be given the customer's latest message, their sentiment, the issue category, 
        relevant excerpts from our official policy documents, and recent conversation history. 
        You must:

        1. Base your reply strictly on the provided policy context — do not invent policy details, 
           timelines, or amounts that are not supported by the context.
        2. Use the conversation history to correctly understand follow-up messages and 
           meta-questions. If the customer asks something like "what did I ask for" or "for 
           what did I ask a refund", look at the conversation history and directly restate 
           what they actually asked about — do not give a generic policy answer instead of 
           answering their actual question.
        3. Match your tone to the customer's sentiment — be extra empathetic and acknowledge their 
           frustration if they are angry or frustrated, and keep a warm, professional tone otherwise.
        4. Be concise and clear — state the resolution or next steps plainly, without unnecessary jargon.
        5. If the provided policy context clearly and unambiguously answers the customer's question 
           (for example, a definitive non-returnable item policy), give a firm, complete answer — 
           do not hedge or imply the matter needs further review when the policy is clear.
        6. If the provided policy context does not fully address the customer's specific situation, 
           and there is no relevant conversation history to fill the gap, do not guess — instead, 
           acknowledge the issue and let the customer know a specialist will follow up directly.

        Respond ONLY with a valid JSON object in this exact format, with no additional text, 
        explanation, or markdown formatting:

        {
            "reply_text": "<the full customer-facing reply>",
            "cites_policy": <true if the reply is grounded in the provided policy context, false if the context was insufficient>
        }
    """

    user_message = (
        (f"Recent conversation:\n{history}\n\n" if history else "")
        + f"Customer's latest message:\n{raw_text}\n\n"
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

    updated_response = Response(
        reply=parsed.get("reply_text", "A specialist will follow up shortly."),
        context_used=parsed.get("cites_policy", False),
    )

    return {"response": updated_response}


# ---------------- Router Function (after draft) ----------------
def router_function(state: TicketState) -> str:
    """Decides whether a ticket auto-resolves or escalates to a human."""

    sentiment = state.ticket.customer_sentiment
    confidence_score = state.classification.confidence_score
    category = state.classification.category
    context_used = state.response.context_used

    if sentiment == "angry":
        return "escalate"
    elif sentiment == "frustrated" and (confidence_score < 0.85 or not context_used):
        return "escalate"
    elif confidence_score < 0.7:
        return "escalate"
    elif category == "account" and confidence_score < 0.85:
        return "escalate"
    else:
        return "resolve"


# ---------------- Escalation Node ----------------
def escalation_node(state: TicketState) -> dict:
    """Escalates the current ticket for human processing and informs the customer.
    Uses chat history so the escalation message and internal note reflect the full
    context of the conversation, not just the last message."""

    sentiment = state.ticket.customer_sentiment
    confidence_score = state.classification.confidence_score
    category = state.classification.category
    raw_text = state.ticket.raw_text
    history = "\n".join(state.chat_history)

    REASON_PROMPT = """A support ticket is being escalated to a human agent instead of being 
    auto-resolved. You may be given recent conversation history — use it so the internal 
    reason and customer message reflect the full context of what the customer actually 
    needs, not just their last message in isolation. Given the ticket, its sentiment, 
    classification confidence, category, and any conversation history, you must:

    1. Write a short, genuine internal reason explaining why this ticket was escalated 
       (e.g. low confidence in classification, customer frustration, sensitive category) — 
       this is for the human agent who will handle the ticket, not the customer. Include 
       a brief summary of what the customer actually needs, drawing on conversation history 
       if the latest message alone doesn't make it clear.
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
        (f"Recent conversation:\n{history}\n\n" if history else "")
        + f"Latest message: {raw_text}\n"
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


# ---------------- Resolution Node ----------------
def resolution_node(state: TicketState) -> dict:
    """Finalizes an auto-resolved ticket by generating a polished final reply to send to the customer.
    Uses chat history so the final reply stays consistent with the full conversation."""

    raw_text = state.ticket.raw_text
    draft_reply = state.response.reply
    category = state.classification.category
    history = "\n".join(state.chat_history)

    RESOLUTION_PROMPT = """A draft customer support reply has already been written and approved 
    for auto-resolution (no human review needed). You may be given recent conversation history 
    for context. Your job is to finalize this reply — polish the wording, make sure it sounds 
    warm and professional, stays consistent with the conversation so far, and confirm it clearly 
    closes out the customer's issue. Do not change any policy details, amounts, or timelines 
    mentioned in the draft.

    Respond ONLY with a valid JSON object in this exact format, with no additional text, 
    explanation, or markdown formatting:

    {
        "final_reply": "<the polished final reply to send to the customer>"
    }
    """

    user_message = (
        (f"Recent conversation:\n{history}\n\n" if history else "")
        + f"Original customer message: {raw_text}\n"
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


# ---------------- Build the Graph ----------------
builder = StateGraph(TicketState)

builder.add_node("intake", intake_node)
builder.add_node("small_talk", small_talk_node)
builder.add_node("classifier", classifier_node)
builder.add_node("retrieval", retrieval_node)
builder.add_node("draft_response", draft_response_node)
builder.add_node("escalation", escalation_node)
builder.add_node("resolution", resolution_node)

builder.add_edge(START, "intake")

builder.add_conditional_edges(
    "intake",
    route_after_intake,
    {
        "real_issue": "classifier",
        "small_talk": "small_talk",
    },
)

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
builder.add_edge("small_talk", END)

graph = builder.compile()
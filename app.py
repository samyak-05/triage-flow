import streamlit as st
from schemas import TicketState, Ticket
from graph import graph

st.set_page_config(
    page_title="TriageFlow Support",
    page_icon="🎫",
    layout="centered",
)

# ---------- Styling ----------
st.markdown("""
<style>
    .block-container { padding-top: 2.5rem; max-width: 760px; }
    [data-testid="stChatMessage"] { padding: 0.3rem 0; }
    .tf-header {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        padding-bottom: 0.75rem;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid rgba(255,255,255,0.08);
    }
    .tf-title { font-size: 1.35rem; font-weight: 700; margin: 0; }
    .tf-subtitle { font-size: 0.82rem; opacity: 0.55; margin-top: 0.15rem; }
</style>
""", unsafe_allow_html=True)

# ---------- Header ----------
col_title, col_action = st.columns([5, 1.2])
with col_title:
    st.markdown(
        """
        <div class="tf-title">🎫 TriageFlow Support</div>
        <div class="tf-subtitle">We typically respond within a few seconds</div>
        """,
        unsafe_allow_html=True,
    )
with col_action:
    st.write("")
    if st.button("Clear chat", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

st.markdown("<div style='margin-bottom:1rem'></div>", unsafe_allow_html=True)

# ---------- Chat state ----------
if "messages" not in st.session_state:
    st.session_state["messages"] = []
    st.session_state["messages"].append({
        "role": "assistant",
        "content": "Hi, thanks for reaching out. Please describe your issue and I'll help you right away.",
        "pipeline": None,
    })


def render_pipeline_details(ticket, classification, retrieval, status):
    """A quiet, optional 'Details' expander. Deliberately does not surface
    internal routing labels like 'small talk detected' — keeps the customer
    experience clean and professional."""

    if not ticket.is_support_issue:
        # Nothing shown at all for casual messages — no badge, no note.
        return

    with st.expander("Details"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Status**")
            st.write("Escalated to a specialist" if status.status == "escalated" else "Resolved")
            st.markdown("**Sentiment**")
            st.write(ticket.customer_sentiment.capitalize())
        with c2:
            st.markdown("**Category**")
            st.write(classification.category.capitalize())
            st.markdown("**Urgency**")
            st.write(classification.urgency.capitalize())
        with c3:
            st.markdown("**Referenced policy**")
            if retrieval.source_docs:
                for src in retrieval.source_docs:
                    st.write(f"• {src}")
            else:
                st.write("—")


# ---------- Render chat history ----------
for msg in st.session_state["messages"]:
    avatar = "🎫" if msg["role"] == "assistant" else "🙂"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        pipeline = msg.get("pipeline")
        if pipeline:
            render_pipeline_details(
                pipeline["ticket"], pipeline["classification"], pipeline["retrieval"], pipeline["status"]
            )

# ---------- Chat input ----------
final_input = st.chat_input("Type your message here...")

if final_input:
    st.session_state["messages"].append({"role": "user", "content": final_input, "pipeline": None})
    with st.chat_message("user", avatar="🙂"):
        st.markdown(final_input)

    with st.chat_message("assistant", avatar="🎫"):
        with st.spinner("Thinking..."):
            recent_messages = st.session_state["messages"][-6:]
            history_lines = [f"{m['role']}: {m['content']}" for m in recent_messages]

            initial_state = TicketState(
                ticket=Ticket(
                    raw_text=final_input,
                    is_support_issue=True,
                    customer_sentiment="general",
                    key_entities=[],
                ),
                chat_history=history_lines,
            )
            result = graph.invoke(initial_state)

        reply_text = result["status"].reply
        st.markdown(reply_text)
        render_pipeline_details(
            result["ticket"], result.get("classification"), result.get("retrieval"), result["status"]
        )

    st.session_state["messages"].append({
        "role": "assistant",
        "content": reply_text,
        "pipeline": {
            "ticket": result["ticket"],
            "classification": result.get("classification"),
            "retrieval": result.get("retrieval"),
            "status": result["status"],
        },
    })
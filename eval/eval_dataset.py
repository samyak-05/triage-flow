"""
eval_dataset.py

A small hand-labeled evaluation set for TriageFlow.
Each entry contains the raw ticket text plus the ground-truth labels
that a human reviewer (you) has assigned by reading the ticket.

Fields:
- text: the raw customer message
- expected_sentiment: what a human would reasonably call the tone
- expected_category: which policy category this ticket belongs to
- expected_route: "escalate" or "resolve" - what SHOULD happen given
  your business rules (angry/frustrated -> escalate, ambiguous -> escalate,
  otherwise resolve)
"""

EVAL_SET = [
    # --- Angry / high-stakes: should ESCALATE ---
    {
        "text": "I was charged twice for my last order (#48291), please refund the extra amount immediately. This is unacceptable!",
        "expected_sentiment": "angry",
        "expected_category": "refund",
        "expected_route": "escalate",
    },
    {
        "text": "This is the THIRD time my package has been delayed. I am absolutely furious and want a full refund NOW.",
        "expected_sentiment": "angry",
        "expected_category": "refund",
        "expected_route": "escalate",
    },
    {
        "text": "Your app crashed and I lost all my cart items right before checkout. Completely unacceptable service.",
        "expected_sentiment": "angry",
        "expected_category": "technical",
        "expected_route": "escalate",
    },
    {
        "text": "I've been on hold for an hour and no one is helping me. This is ridiculous.",
        "expected_sentiment": "angry",
        "expected_category": "other",
        "expected_route": "escalate",
    },

    # --- Frustrated: should ESCALATE ---
    {
        "text": "Hi, I forgot my account password and the reset link isn't working. Can someone help?",
        "expected_sentiment": "frustrated",
        "expected_category": "account",
        "expected_route": "escalate",
    },
    {
        "text": "The laptop I bought last week arrived with a cracked screen. I want a replacement or refund.",
        "expected_sentiment": "frustrated",
        "expected_category": "refund",
        "expected_route": "escalate",
    },
    {
        "text": "My subscription renewed but I cancelled it two weeks ago, why was I still charged $49.99?",
        "expected_sentiment": "frustrated",
        "expected_category": "billing",
        "expected_route": "escalate",
    },
    {
        "text": "Why is my refund taking so long? It's already been 10 days.",
        "expected_sentiment": "frustrated",
        "expected_category": "refund",
        "expected_route": "escalate",
    },

    # --- Calm but ambiguous/vague: should ESCALATE on low confidence ---
    {
        "text": "Something's wrong with my order I think, not sure what happened but it's not right.",
        "expected_sentiment": "general",
        "expected_category": "other",
        "expected_route": "escalate",
    },
    {
        "text": "The website does something weird when I try to check out, not sure how to describe it exactly.",
        "expected_sentiment": "general",
        "expected_category": "technical",
        "expected_route": "escalate",
    },

    # --- Calm, simple, clear: should RESOLVE ---
    {
        "text": "What is your policy on returning opened electronics?",
        "expected_sentiment": "general",
        "expected_category": "refund",
        "expected_route": "resolve",
    },
    {
        "text": "Can you tell me your standard shipping timeframes for international orders?",
        "expected_sentiment": "general",
        "expected_category": "other",
        "expected_route": "resolve",
    },
    {
        "text": "How do I update my email address on my account?",
        "expected_sentiment": "general",
        "expected_category": "account",
        "expected_route": "resolve",
    },
    {
        "text": "Can I change my shipping address before my order ships?",
        "expected_sentiment": "general",
        "expected_category": "other",
        "expected_route": "resolve",
    },

    # --- Happy: should RESOLVE ---
    {
        "text": "Just wanted to say thank you — my order arrived a day early and everything was packed perfectly. Really impressed with the service!",
        "expected_sentiment": "happy",
        "expected_category": "other",
        "expected_route": "resolve",
    },
    {
        "text": "Loved the quality of the product, will definitely order again!",
        "expected_sentiment": "happy",
        "expected_category": "other",
        "expected_route": "resolve",
    },

    # --- Satisfactory / low-stakes: should RESOLVE ---
    {
        "text": "The product is fine, just wanted to confirm the warranty period on it.",
        "expected_sentiment": "satisfactory",
        "expected_category": "other",
        "expected_route": "resolve",
    },
    {
        "text": "Everything was okay with my order, just curious about your loyalty points program.",
        "expected_sentiment": "satisfactory",
        "expected_category": "other",
        "expected_route": "resolve",
    },

    # --- Mildly frustrated, low-stakes: tests whether sentiment alone over-triggers escalation ---
    {
        "text": "Kind of annoyed the discount code didn't apply at checkout, can you explain why?",
        "expected_sentiment": "frustrated",
        "expected_category": "billing",
        "expected_route": "escalate",
    },

    # --- Account-specific ambiguous case: tests category=="account" confidence rule ---
    {
        "text": "Can someone check if my account email is linked correctly? Not sure if it went through.",
        "expected_sentiment": "general",
        "expected_category": "account",
        "expected_route": "escalate",
    },

    # --- Small talk / casual conversation: should be detected as NOT a support issue ---
    {
        "text": "hello how are you",
        "expected_sentiment": "general",
        "expected_category": "N/A",
        "expected_route": "small_talk",
    },
    {
        "text": "thanks so much, have a great day!",
        "expected_sentiment": "happy",
        "expected_category": "N/A",
        "expected_route": "small_talk",
    },
    {
        "text": "just testing this out, no real issue",
        "expected_sentiment": "general",
        "expected_category": "N/A",
        "expected_route": "small_talk",
    },
]
import logging
import re

from app.models import RouteQuery

logger = logging.getLogger(__name__)

QUICK_CHAT_REPLY = "Hello! What topic or question would you like me to research?"
QUICK_SCOPE_REPLY = (
    "I can research machine-learning and AI questions using academic papers. "
    "Try asking about an ML or AI topic."
)

GREETING_SET = {
    "hi",
    "hello",
    "hey",
    "yo",
    "sup",
    "thanks",
    "thank you",
    "good morning",
    "good afternoon",
    "good evening",
    "how are you",
}

SYSTEM_TEXT = """
Route the user's message for a research assistant whose only research scope is
machine learning and artificial intelligence questions that academic papers can answer.

Choose exactly one intent:
- research: a substantive ML/AI research question or topic.
- chitchat: greetings, thanks, small talk, or filler with no research request.
- out_of_scope: requests outside ML/AI research, including other factual questions,
  advice, recipes, weather, travel, and coding tasks unrelated to ML/AI research.

Examples:
- Research: "Does LoRA match full fine-tuning quality?"; "How do transformers compare
  with RNNs?"; "What causes hallucinations in language models?"
- Chitchat: "hi"; "Thanks!"; "How are you?"
- Out of scope: "What's the weather today?"; "How do I make biryani?";
  "Plan a trip to Japan."

For chitchat and out_of_scope, return one short, friendly sentence in quick_reply.
For research, set quick_reply to an empty string. Do not answer the research question.
"""

def _classify_with_llm(question: str) -> RouteQuery:
    # Load provider dependencies only when a message needs model classification.
    from dotenv import load_dotenv
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_groq import ChatGroq

    load_dotenv()
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        max_retries=0,
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_TEXT),
            ("human", "User message: {question}"),
        ]
    )
    chain = prompt | llm.with_structured_output(RouteQuery)
    return chain.invoke({"question": question})


def check_query(question: str) -> RouteQuery:
    """Classify input before starting the paper-research pipeline."""
    normalized = question.strip()
    if len(normalized) < 3 or not any(char.isalpha() for char in normalized):
        return RouteQuery(intent="chitchat", quick_reply=QUICK_CHAT_REPLY)

    greeting_key = re.sub(r"[^\w\s]", "", normalized.casefold()).strip()
    greeting_key = " ".join(greeting_key.split())
    if greeting_key in GREETING_SET:
        return RouteQuery(intent="chitchat", quick_reply=QUICK_CHAT_REPLY)

    try:
        decision = _classify_with_llm(normalized)
    except Exception:
        logger.exception("Query gatekeeper failed; continuing as a research request")
        return RouteQuery(intent="research")

    if decision.intent == "research":
        return decision.model_copy(update={"quick_reply": ""})
    if not decision.quick_reply.strip():
        fallback = QUICK_CHAT_REPLY if decision.intent == "chitchat" else QUICK_SCOPE_REPLY
        return decision.model_copy(update={"quick_reply": fallback})
    return decision

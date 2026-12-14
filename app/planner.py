import logging

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from app.models import ResearchPlan

load_dotenv()
logger = logging.getLogger(__name__)
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.3)

SYSTEM_TEXT = """
You are a neutral research planner.

Break the user's research question into 3-5 specific
sub-questions that collectively investigate the topic.

Rules:
- Do not assume the user's question contains a claim.
- Do not force supporting or opposing perspectives.
- Identify different research dimensions relevant to the question.
- For comparative questions, investigate each approach
  and their direct comparison.
- Include limitations and exceptions where relevant.
- Make each sub-question independently searchable.
- Give each sub-question 1-2 short keyword-style
  search queries suited to arXiv and Semantic Scholar.
- Do not answer the question. Only plan the research.
"""

prompt = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_TEXT), ("human", "{question}")]
)

planner = prompt | llm.with_structured_output(ResearchPlan)


def make_plan(question: str) -> ResearchPlan:
    try:
        return planner.invoke({"question": question})
    except Exception as exc:
        logger.exception("Research planning failed")
        raise RuntimeError(
            "Could not create a research plan. Please try again."
        ) from exc

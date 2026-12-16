from dotenv import load_dotenv
from langchain_community.chat_models.zhipuai import ChatZhipuAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

# from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

# llm = ChatOpenAI(model="gpt-6.2-sol")
llm = ChatZhipuAI(model="glm-4-flash", temperature=0.01)


class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""

    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )


structured_llm_grader = llm.with_structured_output(GradeDocuments, include_raw=True)

system = """You are a grader assessing relevance of a retrieved document to a user question. \n 
    If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. \n
    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ]
)

_retrieval_grader = grade_prompt | structured_llm_grader


def _score_from_text(content: str) -> str | None:
    text = content.strip().lower()
    if text in {"yes", "no"}:
        return text
    return None


def _grade_with_retry(inputs: dict) -> GradeDocuments:
    """glm-4-flash sometimes answers with plain text instead of a tool call."""
    for _ in range(3):
        out = _retrieval_grader.invoke(inputs)
        parsed = out.get("parsed")
        if isinstance(parsed, GradeDocuments):
            return parsed
        content = out["raw"].content
        if isinstance(content, str):
            score = _score_from_text(content)
            if score is not None:
                return GradeDocuments(binary_score=score)
    raise RuntimeError("retrieval grader did not return a binary score")


retrieval_grader = RunnableLambda(_grade_with_retry)

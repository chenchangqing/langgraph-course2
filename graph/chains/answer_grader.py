from dotenv import load_dotenv
from langchain_community.chat_models.zhipuai import ChatZhipuAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

load_dotenv()

llm = ChatZhipuAI(model="glm-4-flash", temperature=0.01)


class GradeAnswer(BaseModel):
    """Binary score for whether the answer addresses the question."""

    binary_score: bool = Field(
        description="Answer addresses the question, 'yes' or 'no'"
    )


structured_llm_grader = llm.with_structured_output(GradeAnswer, include_raw=True)

system = """You are a grader assessing whether an answer addresses / resolves a question \n 
     Give a binary score 'yes' or 'no'. Yes' means that the answer resolves the question."""
answer_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
    ]
)

_answer_grader = answer_prompt | structured_llm_grader


def _score_from_text(content: str) -> bool | None:
    text = content.strip().lower()
    if text == "yes":
        return True
    if text == "no":
        return False
    return None


def _grade_with_retry(inputs: dict) -> GradeAnswer:
    """glm-4-flash sometimes answers with plain text instead of a tool call."""
    for _ in range(3):
        out = _answer_grader.invoke(inputs)
        parsed = out.get("parsed")
        if isinstance(parsed, GradeAnswer):
            return parsed
        content = out["raw"].content
        if isinstance(content, str):
            score = _score_from_text(content)
            if score is not None:
                return GradeAnswer(binary_score=score)
    raise RuntimeError("answer grader did not return a binary score")


answer_grader = RunnableLambda(_grade_with_retry)

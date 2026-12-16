from dotenv import load_dotenv
from langchain_community.chat_models.zhipuai import ChatZhipuAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

load_dotenv()

llm = ChatZhipuAI(model="glm-4-flash", temperature=0.01)


class GradeHallucinations(BaseModel):
    """Binary score for hallucination present in generation answer."""

    binary_score: bool = Field(
        description="Answer is grounded in the facts, 'yes' or 'no'"
    )


structured_llm_grader = llm.with_structured_output(GradeHallucinations, include_raw=True)

system = """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. \n 
     Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts."""
hallucination_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Set of facts: \n\n {documents} \n\n LLM generation: {generation}"),
    ]
)

_hallucination_grader = hallucination_prompt | structured_llm_grader


def _score_from_text(content: str) -> bool | None:
    text = content.strip().lower()
    if text == "yes":
        return True
    if text == "no":
        return False
    return None


def _grade_with_retry(inputs: dict) -> GradeHallucinations:
    """glm-4-flash sometimes answers with plain text instead of a tool call."""
    for _ in range(3):
        out = _hallucination_grader.invoke(inputs)
        parsed = out.get("parsed")
        if isinstance(parsed, GradeHallucinations):
            return parsed
        content = out["raw"].content
        if isinstance(content, str):
            score = _score_from_text(content)
            if score is not None:
                return GradeHallucinations(binary_score=score)
    raise RuntimeError("hallucination grader did not return a binary score")


hallucination_grader = RunnableLambda(_grade_with_retry)

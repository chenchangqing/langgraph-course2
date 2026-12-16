from typing import Literal

from dotenv import load_dotenv
from langchain_community.chat_models.zhipuai import ChatZhipuAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

# from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

# llm = ChatOpenAI(model="gpt-6.2-sol")
llm = ChatZhipuAI(model="glm-4-flash", temperature=0.01)


class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""

    datasource: Literal["vectorstore", "websearch"] = Field(
        ...,
        description="Given a user question choose to route it to web search or a vectorstore.",
    )


structured_llm_router = llm.with_structured_output(RouteQuery, include_raw=True)

system = """You are an expert at routing a user question to a vectorstore or web search.
The vectorstore contains documents related to agents, prompt engineering, and adversarial attacks.
Use the vectorstore for questions on these topics. For all else, use web-search."""
route_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "{question}"),
    ]
)

_question_router = route_prompt | structured_llm_router

Datasource = Literal["vectorstore", "websearch"]


def _datasource_from_text(content: str) -> Datasource | None:
    compact = content.strip().lower().replace("-", "").replace(" ", "").replace("_", "")
    if compact == "vectorstore" or compact == "websearch":
        return compact
    has_vector = "vectorstore" in compact
    has_web = "websearch" in compact
    if has_vector and not has_web:
        return "vectorstore"
    if has_web and not has_vector:
        return "websearch"
    return None


def _route_with_retry(inputs: dict) -> RouteQuery:
    """glm-4-flash sometimes answers with plain text instead of a tool call."""
    for _ in range(3):
        out = _question_router.invoke(inputs)
        parsed = out.get("parsed")
        if isinstance(parsed, RouteQuery):
            return parsed
        content = out["raw"].content
        if isinstance(content, str):
            datasource = _datasource_from_text(content)
            if datasource is not None:
                return RouteQuery(datasource=datasource)
    raise RuntimeError("question router did not return a datasource")


question_router = RunnableLambda(_route_with_retry)

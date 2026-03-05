from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama

# The ellipsis in the arg list of Field indicates that the field is required
# when an object of this class is created.

class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""
    datasource: Literal["vectorstore", "websearch"] = Field(
        ...,
        description="Given a user question choose to route it to a vectorstore or web search"
    )

llm = ChatOllama(model="gpt-oss", base_url="http://localhost:11434", temperature=0.0)
structured_llm_router = llm.with_structured_output(RouteQuery)

system = """You are an expert at routing a user question to a vectorstore or web search.
The vectorstore contains documents related to agents, prompt engineering, and adversarial attacks.
Use the vectorstore for questions on those topics. For all else, use web search.

Always respond with either 'vectorstore' or 'websearch'.
"""

route_prompt = ChatPromptTemplate.from_messages([
    ("system", system),
    ("human", "Question: {question}"),
])

question_router = route_prompt | structured_llm_router



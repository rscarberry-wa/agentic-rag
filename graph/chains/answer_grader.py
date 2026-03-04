from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama

llm = ChatOllama(model="gpt-oss", base_url="http://localhost:11434", temperature=0.0)

class GradeAnswer(BaseModel):
    """Binary score to determine if an answer addresses the question."""
    binary_score: bool = Field(description="Answer is relevant to the question, 'yes' or 'no'")

structured_llm_grader = llm.with_structured_output(GradeAnswer)

system = """You are a grader assessing whether an LLM answer addresses / resolves the user question. \n
 Give a binary score, 'yes' or 'no', with 'yes' indicating that the answer from the LLM generation resolves the question."""

answer_prompt = ChatPromptTemplate.from_messages([
    ("system", system),
    ("human", "Question: {question}\nLLM generation: {generation}"),
])

answer_grader = answer_prompt | structured_llm_grader

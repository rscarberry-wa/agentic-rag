from graph.chains.answer_grader import answer_grader
from graph.chains.retrieval_grader import GradeDocuments, retrieval_grader
from graph.chains.generation import generation_chain
from graph.chains.hallucination_grader import hallucination_grader
from graph.chains.router import question_router, RouteQuery
from ingestion import retriever
from pprint import pprint

def test_retrieval_grader_answer_yes() -> None:
    question = "memory"
    docs = retriever.invoke(question)
    doc_txt = docs[1].page_content
    assert retrieval_grader.invoke({"document": doc_txt, "question": question}).binary_score == "yes"

def test_retrieval_grader_answer_no() -> None:
    question = "pizza"
    docs = retriever.invoke(question)
    doc_txt = docs[0].page_content
    assert retrieval_grader.invoke({"document": doc_txt, "question": question}).binary_score == "no"

def test_generation_chain() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    generation = generation_chain.invoke({"context": docs, "question": question})
    pprint(generation)

def test_hallucination_grader_yes() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    generation = generation_chain.invoke({"context": docs, "question": question})
    assert hallucination_grader.invoke({"documents": docs, "generation": generation}).binary_score

def test_hallucination_grader_no() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    generation = "Mt Everest is supposedly the highest mountain in the world."
    assert not hallucination_grader.invoke({"documents": docs, "generation": generation}).binary_score

def test_answer_grader_yes() -> None:
    question = "what is a mouse?"
    generation = "A mouse is a small mammal in the rodent family."
    assert answer_grader.invoke({"question": question, "generation": generation}).binary_score

def test_answer_grader_no() -> None:
    question = "what is a mouse?"
    generation = "I love my pet rock. It is cute and cuddly and I never have to feed it."
    assert not answer_grader.invoke({"question": question, "generation": generation}).binary_score

def test_router_to_vectorstore() -> None:
    question = "what is agent memory?"
    res: RouteQuery = question_router.invoke({"question" : question})
    assert res.datasource == "vectorstore"

def test_router_to_web_search() -> None:
    question = "what is the value of my original pet rock?"
    res: RouteQuery = question_router.invoke({"question" : question})
    assert res.datasource == "websearch"
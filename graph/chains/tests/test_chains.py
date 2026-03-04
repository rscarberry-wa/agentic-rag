from graph.chains.retrieval_grader import GradeDocuments, retrieval_grader
from graph.chains.generation import generation_chain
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

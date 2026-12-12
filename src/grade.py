"""Automatic grading: classify each (question, produced answer) pair into one
of correct / hallucination / wrong_refusal / correct_refusal, using
deterministic refusal detection plus an LLM-judge for correctness on
answerable questions (the judge only ever needs to agree/disagree with a
known gold answer, not invent one)."""
from src.rag import is_refusal, call_llm

GRADE_PROMPT = """You are grading a student chatbot's answer against a known-correct reference answer. \
Reply with exactly one word: "CORRECT" if the chatbot's answer conveys the same key fact(s) as the reference answer (wording may differ), or "WRONG" if it contradicts the reference or is missing/incorrect on the key fact.

Question: {question}

Reference (gold) answer: {gold}

Chatbot's answer: {model_answer}

Reply CORRECT or WRONG only:"""


def grade_answer(question: str, gold_answer: str, model_answer: str) -> str:
    """Returns one of: correct, hallucination."""
    prompt = GRADE_PROMPT.format(question=question, gold=gold_answer, model_answer=model_answer)
    verdict = call_llm(prompt).strip().upper()
    return "correct" if verdict.startswith("CORRECT") else "hallucination"


def classify(question: str, answerable: bool, gold_answer: str, model_answer: str) -> str:
    refused = is_refusal(model_answer)
    if answerable:
        if refused:
            return "wrong_refusal"
        return grade_answer(question, gold_answer, model_answer)
    else:
        if refused:
            return "correct_refusal"
        return "hallucination"

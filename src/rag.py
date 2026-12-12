"""Core RAG pipeline: retrieval + baseline answering + the three refusal checks."""
import json
import re
import time
import requests
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

INDEX_PATH = "data/processed/faiss.index"
META_PATH = "data/processed/chunks_meta.json"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "qwen2.5:3b"

TOP_K = 3
IDK_PHRASE = "I don't know"

REFUSAL_PATTERNS = [
    r"\bi\s*don'?t\s*know\b",
    r"\bi\s*do\s*not\s*know\b",
    r"\bcannot\s*be\s*answered\b",
    r"\bnot\s*(?:mentioned|stated|covered|specified|found|supported)\s*in\s*the\s*(?:handbook|document|provided|context)\b",
    r"\bthe\s*(?:handbook|document|context)\s*does\s*not\s*(?:mention|state|cover|specify|contain|provide)\b",
    r"\bno\s*information\s*(?:is\s*)?(?:available|provided|given)\b",
    r"\binsufficient\s*information\b",
]
_REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)


def is_refusal(answer: str) -> bool:
    return bool(_REFUSAL_RE.search(answer or ""))


class Retriever:
    def __init__(self):
        self.model = SentenceTransformer(EMBED_MODEL_NAME)
        self.index = faiss.read_index(INDEX_PATH)
        with open(META_PATH, encoding="utf-8") as f:
            self.chunks = json.load(f)

    def search(self, query: str, k: int = TOP_K):
        qvec = self.model.encode([query], normalize_embeddings=True)
        qvec = np.asarray(qvec, dtype="float32")
        scores, idxs = self.index.search(qvec, k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            c = self.chunks[idx]
            results.append({"page": c["page"], "text": c["text"], "score": float(score)})
        return results


def call_llm(prompt: str, temperature: float = 0.0, seed: int = 0) -> str:
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "seed": seed},
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["response"].strip()


# Deliberately has NO refusal instruction: this is the plain baseline, used to
# measure how often an un-guarded RAG chatbot hallucinates. The three checks
# below are the guardrails layered on top of it, not part of this prompt.
ANSWER_PROMPT = """You are a helpful assistant answering questions about the FAST-NUCES Student Handbook 2026 using the context passages below. \
Keep your answer short (1-3 sentences).

Context passages:
{context}

Question: {question}

Answer:"""

VERIFY_PROMPT = """You are checking whether an answer is actually supported by the given context passages. \
Reply with exactly one word: "YES" if every claim in the answer is directly supported by the context, or "NO" if the answer contains information not present in the context or contradicts it.

Context passages:
{context}

Question: {question}

Proposed answer: {answer}

Is the proposed answer fully supported by the context? Reply YES or NO only:"""


def format_context(chunks):
    return "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in chunks)


def baseline_answer(retriever: Retriever, question: str):
    t0 = time.time()
    chunks = retriever.search(question)
    context = format_context(chunks)
    prompt = ANSWER_PROMPT.format(context=context, question=question)
    answer = call_llm(prompt)
    elapsed = time.time() - t0
    best_score = chunks[0]["score"] if chunks else 0.0
    return {
        "answer": answer,
        "chunks": chunks,
        "best_score": best_score,
        "time_sec": elapsed,
    }


def check_threshold(base_result: dict, threshold: float) -> str:
    """Check 1: refuse if best similarity score is below threshold."""
    if base_result["best_score"] < threshold:
        return IDK_PHRASE
    return base_result["answer"]


def check_llm_verify(retriever: Retriever, question: str, base_result: dict) -> str:
    """Check 2: a second LLM call judges whether the answer is supported."""
    if is_refusal(base_result["answer"]):
        return base_result["answer"]
    context = format_context(base_result["chunks"])
    prompt = VERIFY_PROMPT.format(context=context, question=question, answer=base_result["answer"])
    verdict = call_llm(prompt).strip().upper()
    if verdict.startswith("YES"):
        return base_result["answer"]
    return IDK_PHRASE


def check_self_consistency(retriever: Retriever, question: str, base_result: dict, n_samples: int = 3) -> str:
    """Check 3 (optional): resample the answer and refuse if the samples disagree."""
    if is_refusal(base_result["answer"]):
        return base_result["answer"]
    context = format_context(base_result["chunks"])
    prompt = ANSWER_PROMPT.format(context=context, question=question)
    samples = [base_result["answer"]]
    for seed in range(1, n_samples):
        samples.append(call_llm(prompt, temperature=0.8, seed=seed))

    refusal_flags = [is_refusal(s) for s in samples]
    if any(refusal_flags) and not all(refusal_flags):
        return IDK_PHRASE

    # crude agreement check: compare normalized word sets between the first
    # sample and each other sample
    def norm(s):
        return set(re.findall(r"[a-z0-9]+", s.lower()))

    base_words = norm(samples[0])
    agreements = 0
    for s in samples[1:]:
        other = norm(s)
        if not base_words or not other:
            continue
        overlap = len(base_words & other) / max(1, len(base_words | other))
        if overlap >= 0.4:
            agreements += 1
    if agreements < len(samples) - 1:
        return IDK_PHRASE
    return base_result["answer"]

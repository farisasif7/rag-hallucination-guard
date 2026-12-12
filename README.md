# RAG Hallucination Guard

Detecting and reducing hallucinations in a document-based RAG chatbot — a case
study on the FAST-NUCES Student Handbook 2026.

Course project for **Advanced AI** (MS in Artificial Intelligence, FAST-NUCES
Karachi), supervised by Dr. Muhammad Farrukh Shahid.

**Paper:** [`paper/FAST-NUCES_RAG_Hallucination_Paper.pdf`](paper/FAST-NUCES_RAG_Hallucination_Paper.pdf)
(IEEE conference format, 3 pages)

## What this is

A small, fully free, locally-run Retrieval-Augmented Generation (RAG) chatbot
built over a real institutional PDF (the FAST-NUCES Student Handbook 2026),
plus a hand-written 60-question test set (40 answerable with page citations,
20 deliberately unanswerable) used to measure how often the chatbot
hallucinates, and whether three lightweight guardrails reduce that:

1. **Baseline** — unguarded RAG, no refusal logic.
2. **Check 1 — similarity threshold**: refuse when the top retrieval score is
   below a tuned cutoff.
3. **Check 2 — LLM verification**: a second LLM call checks whether the
   answer is actually supported by the retrieved passages.
4. **Check 3 — self-consistency**: resample the answer 3x and refuse on
   disagreement.

Everything runs on a laptop at zero monetary cost: `sentence-transformers`
(`all-MiniLM-L6-v2`) + FAISS for retrieval, and a local `qwen2.5:3b` model
served through [Ollama](https://ollama.com) for generation/judging — no API
keys, no paid accounts.

## Headline result (45-question held-out test set)

| Version | Correct | Hallucination | Wrong refusal | Correct refusal |
|---|---|---|---|---|
| Baseline | 28/30 | 16 | 0 | 1/15 |
| Check 1 (threshold) | 28/30 | 6 | 0 | 11/15 |
| Check 2 (LLM-verify) | 23/30 | 2 | 6 | 14/15 |
| Check 3 (self-consistency) | 25/30 | 10 | 3 | 7/15 |

The unguarded baseline fabricates an answer to nearly every question the
handbook doesn't cover. A free similarity threshold fixes most of that at no
cost to correctness. The fancier LLM-verification check catches even more
unanswerable questions, but wrongly rejects 6 correct, verbatim-supported
answers — a reproducible example of LLM-judge bias. Full discussion in the
paper.

![Results chart](results/summary_chart.png)

## Repo layout

```
data/
  raw/             source PDF (gitignored — see Dataset below)
  processed/       extracted pages, chunks, FAISS index + metadata
  qa/questions.json  60 hand-written Q&A pairs (dev/test split)
src/
  extract_text.py   PDF -> per-page text
  chunk.py          dedup + overlapping word-chunking
  embed_index.py    sentence-transformer embeddings -> FAISS index
  rag.py            retriever, LLM calls, baseline + 3 guardrail checks
  grade.py          LLM-judge grading of answers
  evaluate.py        driver: runs a version over a question split
  grade_runner.py    grades raw results, writes summary CSV
results/            raw/graded results, summary CSV, chart
notebooks/demo.ipynb  runnable walkthrough of the whole pipeline
paper/              IEEE template, build script, final paper (docx + pdf)
```

## Dataset

The source PDF (`data/raw/Student_Handbook_2026.pdf`) is a public document
published by FAST-NUCES; it is **not redistributed in this repo** for
copyright cleanliness. Download it yourself and place it at that path:

```powershell
Invoke-WebRequest -Uri "https://nu.edu.pk/public/downloads/Student_Handbook_2026.pdf" -OutFile "data/raw/Student_Handbook_2026.pdf"
```

## Reproducing the pipeline

Requires Python 3.11+, and [Ollama](https://ollama.com) running locally with
`qwen2.5:3b` pulled (`ollama pull qwen2.5:3b`).

```powershell
pip install sentence-transformers faiss-cpu pypdf

python -m src.extract_text
python -m src.chunk
python -m src.embed_index

python -m src.evaluate --split dev --threshold 0.50 --out results/dev_raw.json
python -m src.evaluate --split test --threshold 0.50 --out results/test_raw.json
python -m src.grade_runner --in_path results/test_raw.json --graded_out results/test_graded.json --summary_out results/test_summary.csv
```

Or open `notebooks/demo.ipynb` for a shorter, interactive walkthrough (also
runnable on Colab against the same `src/` and `data/` folders).

## Paper

The final IEEE-format paper is built programmatically from the official IEEE
conference Word template via `paper/build_docx.py` (preserves the template's
styles/numbering/two-column layout exactly) — see that file to regenerate it
after any result changes.

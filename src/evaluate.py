"""Run all four chatbot versions over the question set and grade them."""
import argparse
import json
import time

from src.rag import (
    Retriever,
    baseline_answer,
    check_threshold,
    check_llm_verify,
    check_self_consistency,
)
from src.grade import classify

QUESTIONS_PATH = "data/qa/questions.json"


def load_questions(split=None):
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        qs = json.load(f)
    if split:
        qs = [q for q in qs if q["split"] == split]
    return qs


def run_version(name, questions, retriever, threshold=None, out_path=None, run_check3=True):
    results = []
    partial_path = (out_path + ".partial.jsonl") if out_path else None
    partial_f = open(partial_path, "w", encoding="utf-8") if partial_path else None
    for i, q in enumerate(questions, 1):
        t0 = time.time()
        base = baseline_answer(retriever, q["question"])

        versions = {"baseline": base["answer"]}
        versions["check1_threshold"] = check_threshold(base, threshold) if threshold is not None else None
        versions["check2_llm_verify"] = check_llm_verify(retriever, q["question"], base)
        if run_check3:
            versions["check3_self_consistency"] = check_self_consistency(retriever, q["question"], base)

        record = {
            "id": q["id"],
            "question": q["question"],
            "answerable": q["answerable"],
            "gold_answer": q["answer"],
            "gold_page": q["page"],
            "best_score": base["best_score"],
            "retrieved_page_top1": base["chunks"][0]["page"] if base["chunks"] else None,
            "time_sec": round(time.time() - t0, 2),
            "answers": versions,
        }
        results.append(record)
        print(f"[{name}] {i}/{len(questions)} {q['id']} best_score={base['best_score']:.3f} "
              f"({record['time_sec']}s)", flush=True)
        if partial_f:
            partial_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            partial_f.flush()

    if partial_f:
        partial_f.close()
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    return results


def grade_results(results):
    graded = []
    for r in results:
        g = dict(r)
        g["categories"] = {}
        for version_name, answer in r["answers"].items():
            if answer is None:
                continue
            g["categories"][version_name] = classify(
                r["question"], r["answerable"], r["gold_answer"], answer
            )
        graded.append(g)
    return graded


def summarize(graded, versions):
    summary = {}
    for v in versions:
        counts = {"correct": 0, "hallucination": 0, "wrong_refusal": 0, "correct_refusal": 0}
        for g in graded:
            cat = g["categories"].get(v)
            if cat:
                counts[cat] += 1
        summary[v] = counts
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-check3", action="store_true")
    args = parser.parse_args()

    questions = load_questions(args.split)
    retriever = Retriever()
    results = run_version(
        args.split, questions, retriever, threshold=args.threshold,
        out_path=args.out, run_check3=not args.no_check3,
    )
    print(f"Done. Wrote {len(results)} records to {args.out}")

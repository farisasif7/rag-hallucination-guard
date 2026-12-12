"""Load raw evaluation results, grade them, and write graded + summary outputs."""
import argparse
import csv
import json

from src.evaluate import grade_results, summarize

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_path", required=True)
    parser.add_argument("--graded_out", required=True)
    parser.add_argument("--summary_out", required=True)
    args = parser.parse_args()

    with open(args.in_path, encoding="utf-8") as f:
        results = json.load(f)

    versions = [v for v in results[0]["answers"].keys() if results[0]["answers"][v] is not None]

    graded = grade_results(results)
    with open(args.graded_out, "w", encoding="utf-8") as f:
        json.dump(graded, f, ensure_ascii=False, indent=2)

    summary = summarize(graded, versions)

    with open(args.summary_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["version", "correct", "hallucination", "wrong_refusal", "correct_refusal"])
        for v, counts in summary.items():
            writer.writerow([v, counts["correct"], counts["hallucination"],
                              counts["wrong_refusal"], counts["correct_refusal"]])

    avg_time = sum(r["time_sec"] for r in results) / len(results)
    print(json.dumps(summary, indent=2))
    print(f"Mean baseline-call latency per question: {avg_time:.1f}s "
          f"(baseline retrieval+generation only; checks 2/3 add further calls)")

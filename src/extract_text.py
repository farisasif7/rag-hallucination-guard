"""Extract per-page text from the handbook PDF into a clean, page-tagged text file."""
import re
import pypdf

RAW_PDF = "data/raw/Student_Handbook_2026.pdf"
OUT_PATH = "data/processed/handbook_pages.jsonl"


def clean_page_text(text: str) -> str:
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    lines = [ln.strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines)


def main():
    reader = pypdf.PdfReader(RAW_PDF)
    import json

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for i, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = clean_page_text(raw)
            f.write(json.dumps({"page": i, "text": cleaned}, ensure_ascii=False) + "\n")
    print(f"Wrote {len(reader.pages)} pages to {OUT_PATH}")


if __name__ == "__main__":
    main()

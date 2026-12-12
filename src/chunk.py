"""Deduplicate the repeated physical pages in the handbook PDF and split into
overlapping word-based chunks, each tagged with its citation page number."""
import json
import re

PAGES_PATH = "data/processed/handbook_pages.jsonl"
OUT_PATH = "data/processed/chunks.jsonl"

CHUNK_WORDS = 180
OVERLAP_WORDS = 40

# Every page repeats this 3-line boilerplate header, but with a different page
# numeral (roman in the front matter, arabic in the body) -- strip it before
# comparing pages for duplicates or embedding them, so it doesn't mask real
# duplicate content and doesn't dilute retrieval with repeated noise.
HEADER_RE = re.compile(
    r"^Student Handbook 2026\n[IVXLCDM0-9]+\nNATIONAL UNIVERSITY OF COMPUTER AND EMERGING SCIENCES\n",
    re.IGNORECASE,
)


def strip_header(text: str) -> str:
    return HEADER_RE.sub("", text).strip()


def load_pages():
    pages = []
    with open(PAGES_PATH, encoding="utf-8") as f:
        for line in f:
            pages.append(json.loads(line))
    return pages


def dedup_pages(pages):
    """The source PDF repeats every content page's body twice in a row (8&9,
    10&11, ...), under two different page numerals. Strip the header, then
    keep one copy, citing the lower (first) page number."""
    kept = []
    i = 0
    while i < len(pages):
        cur = pages[i]
        cur_body = strip_header(cur["text"])
        if not cur_body:
            i += 1
            continue
        if i + 1 < len(pages) and strip_header(pages[i + 1]["text"]) == cur_body:
            kept.append({"page": cur["page"], "text": cur_body})
            i += 2
        else:
            kept.append({"page": cur["page"], "text": cur_body})
            i += 1
    return kept


def chunk_page(text: str, page: int):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + CHUNK_WORDS, len(words))
        chunk_text = " ".join(words[start:end])
        chunks.append({"page": page, "text": chunk_text})
        if end == len(words):
            break
        start = end - OVERLAP_WORDS
    return chunks


def main():
    pages = dedup_pages(load_pages())
    all_chunks = []
    for p in pages:
        all_chunks.extend(chunk_page(p["text"], p["page"]))

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for idx, c in enumerate(all_chunks):
            c["chunk_id"] = idx
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"{len(pages)} unique pages -> {len(all_chunks)} chunks written to {OUT_PATH}")


if __name__ == "__main__":
    main()

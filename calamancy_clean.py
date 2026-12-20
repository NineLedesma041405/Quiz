from pathlib import Path
import calamancy

MODEL_NAME = "tl_calamancy_md"
BATCH_SIZE = 512
LOG_EVERY = 5000

INPUT_TXT = Path("Raw_clean.txt")

OUT_CLEAN_TXT = Path("Raw_nopn.txt")
OUT_PROPN_TXT = Path("proper_nouns.txt")

nlp = calamancy.load(
    MODEL_NAME,
    disable=["morphologizer", "trainable_lemmatizer", "parser"],
)


def mask_line_proper_nouns(line: str, doc) -> tuple[str, list[str]]:
    spans_to_drop = []  # pairs to remove
    removed_texts = []  # words to remove

    for ent in doc.ents:
        if ent.text[:1].isupper():
            spans_to_drop.append((ent.start_char, ent.end_char))
            removed_texts.append(ent.text)

    for token in doc:
        if not token.is_space and token.pos_ == "PROPN" and token.text[:1].isupper():
            spans_to_drop.append((token.idx, token.idx + len(token.text)))
            removed_texts.append(token.text)

    if not spans_to_drop:
        return line, []

    spans_to_drop.sort()
    merged = [spans_to_drop[0]]
    for start, end in spans_to_drop[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))

    pieces = []
    cursor = 0
    for start, end in merged:
        if start > cursor:
            pieces.append(line[cursor:start])
        cursor = end
    if cursor < len(line):
        pieces.append(line[cursor:])

    cleaned_line = " ".join("".join(pieces).split())
    return cleaned_line, removed_texts


def main():
    with open(INPUT_TXT, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    total_lines = len(lines)
    kept_count = 0
    removed_count = 0

    with (
        open(OUT_CLEAN_TXT, "w", encoding="utf-8") as f_clean,
        open(OUT_PROPN_TXT, "w", encoding="utf-8") as f_propn,
    ):
        for idx, (line, doc) in enumerate(
            zip(lines, nlp.pipe(lines, batch_size=BATCH_SIZE)), start=1
        ):
            cleaned_line, removed = mask_line_proper_nouns(line, doc)

            if removed:
                f_propn.write("\n".join(removed) + "\n")
                removed_count += len(removed)

            if cleaned_line:
                f_clean.write(cleaned_line + "\n")
                kept_count += 1

            if idx % LOG_EVERY == 0:
                f_clean.flush()
                f_propn.flush()
                print(
                    f"Progress: {idx:,}/{total_lines:,} lines | "
                    f"kept={kept_count:,} | removed={removed_count:,}"
                )

    print(f"Done. {kept_count:,} lines were kept.")
    print(f"Removed {removed_count:,} proper nouns.")


if __name__ == "__main__":
    main()
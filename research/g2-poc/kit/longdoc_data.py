"""Long-document grounded QA with a verbatim citation (deterministic, CPU). Each row is a SQuAD v1.1 question over a
"document": its own paragraph hidden among distractor paragraphs from other articles, numbered [P1]..[Pn] one per line,
grown to a token budget (the bucket). The reference answers are joined by ``|||`` for the ``citation`` reward
(halo/rewards/graders/citation.py). Train rows come from SQuAD train, replay rows from SQuAD validation (held out).

    python3 longdoc_data.py <out_dir> [--train-per-bucket 88] [--replay-per-bucket 16] [--small]
writes train.jsonl (buckets interleaved) and replay_<bucket>.jsonl; the same arguments always write the same files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

TRAIN_BUCKETS = (4096, 8192, 16384)
REPLAY_BUCKETS = (4096, 16384, 32768)
# Room left in a bucket for the system prompt, the question, the chat template and the completion.
HEADROOM = 640
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
SYSTEM_PROMPT = (
    "Answer the question using the document. End your reply with exactly these two lines:\n"
    "Answer: <short answer>\n"
    'Evidence: [P<n>] "<a short span copied word for word from paragraph P<n> that contains the answer>"'
)
SEED = 20261205


def _pool(split, tokenizer) -> tuple[list[dict], dict[str, list[int]]]:
    """Unique paragraphs (one line each) with token counts, and each article's paragraph indices."""
    seen, paragraphs, by_title = {}, [], {}
    for row in split:
        text = " ".join(row["context"].split())
        if text in seen:
            continue
        seen[text] = len(paragraphs)
        by_title.setdefault(row["title"], []).append(len(paragraphs))
        paragraphs.append({"text": text, "title": row["title"]})
    lengths = tokenizer([p["text"] for p in paragraphs], add_special_tokens=False)["input_ids"]
    for p, ids in zip(paragraphs, lengths, strict=True):
        p["tokens"] = len(ids) + 4  # the tag and the blank line
    return paragraphs, by_title


def build_rows(split, tokenizer, buckets, per_bucket: int, seed: int) -> list[dict]:
    paragraphs, _ = _pool(split, tokenizer)
    index = {p["text"]: i for i, p in enumerate(paragraphs)}
    rng = random.Random(seed)
    questions = list(range(len(split)))
    rng.shuffle(questions)
    rows, q = [], 0
    for round_ in range(per_bucket):
        for bucket in buckets:
            row = split[questions[q]]
            q += 1
            gold = index[" ".join(row["context"].split())]
            budget = bucket - HEADROOM
            chosen, total = [gold], paragraphs[gold]["tokens"]
            while total < budget:
                pick = rng.randrange(len(paragraphs))
                if pick in chosen or paragraphs[pick]["title"] == row["title"]:
                    continue
                if total + paragraphs[pick]["tokens"] > budget:
                    break
                chosen.append(pick)
                total += paragraphs[pick]["tokens"]
            rest = chosen[1:]
            rng.shuffle(rest)
            depth = rng.randrange(len(chosen))
            order = rest[:depth] + [gold] + rest[depth:]
            document = "\n\n".join(f"[P{k + 1}] {paragraphs[i]['text']}" for k, i in enumerate(order))
            prompt = f"Document:\n{document}\n\nQuestion: {row['question'].strip()}"
            answers = list(dict.fromkeys(a.strip() for a in row["answers"]["text"] if a.strip()))
            rows.append({"prompt": prompt, "answer": "|||".join(answers), "bucket": bucket,
                         "gold_tag": f"P{depth + 1}", "doc_tokens": total, "id": row["id"]})
    return rows


def main(argv=None) -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("out_dir", type=Path)
    cli.add_argument("--train-per-bucket", type=int, default=88)
    cli.add_argument("--replay-per-bucket", type=int, default=16)
    cli.add_argument("--small", action="store_true", help="probe mode: a slice of SQuAD, few rows")
    opts = cli.parse_args(argv)
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    train = load_dataset("rajpurkar/squad", split="train[:6000]" if opts.small else "train")
    valid = load_dataset("rajpurkar/squad", split="validation[:3000]" if opts.small else "validation")
    opts.out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    rows = build_rows(train, tokenizer, TRAIN_BUCKETS, opts.train_per_bucket, SEED)
    files = {"train.jsonl": rows}
    for bucket in REPLAY_BUCKETS:
        files[f"replay_{bucket}.jsonl"] = build_rows(valid, tokenizer, (bucket,), opts.replay_per_bucket, SEED + bucket)
    for name, rows in files.items():
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (opts.out_dir / name).write_text(text)
        digest.update(text.encode())
        sizes = sorted(len(tokenizer(r["prompt"], add_special_tokens=False)["input_ids"]) for r in rows)
        print(f"[longdoc] {name}: {len(rows)} rows, prompt tokens min {sizes[0]} median {sizes[len(sizes) // 2]} "
              f"max {sizes[-1]}", flush=True)
    (opts.out_dir / "DONE").write_text(digest.hexdigest() + "\n")
    print(f"[longdoc] sha256 {digest.hexdigest()}", flush=True)


if __name__ == "__main__":
    main()

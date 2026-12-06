"""
make_qa.py -- generate a question-answer dataset from the rule chunks with Groq.

What it does
  1. For every chunk in data/processed/chunks.jsonl, asks a Groq-hosted LLM for
     1-3 QA pairs answerable ONLY from that chunk.
       - The API key is read from GROQ_API_KEY: the shell environment first,
         then the git-ignored .env file in the project root.
       - Rate-limit and server errors are retried with exponential backoff
         (honouring Groq's Retry-After header when present).
       - Each finished chunk is appended to data/qa/qa_progress.jsonl
         immediately, so a crash or a daily-quota stop can be resumed by simply
         running the script again.
  2. Splits by SOURCE CHUNK into train.jsonl and a ~50-question test.jsonl, so
     no chunk feeds both sides.
  3. Exports the test set to test_review.csv (question, answer, source text) for
     manual checking.

Inputs   configs/paths.yaml, configs/qa.yaml, data/processed/chunks.jsonl,
         GROQ_API_KEY (shell env or .env)
Outputs  data/qa/qa_progress.jsonl, data/qa/train.jsonl, data/qa/test.jsonl,
         data/qa/test_review.csv
         Each QA line: {question, answer, source_chunk_id}

Run      python src/make_qa.py            # all chunks (resumable)
         python src/make_qa.py --limit 3  # only the first 3 chunks
         python src/make_qa.py --split_only   # re-split existing progress
"""

# --- Server safety: set these BEFORE anything can import torch. -------------
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # count GPUs like nvidia-smi
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")        # 0 = RTX A6000
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))

import torch  # noqa: E402  (imported only for the GPU guard)

if not torch.cuda.is_available():
    raise SystemExit("CUDA not available; expected the NVIDIA RTX A6000")
print(f"GPU: {torch.cuda.get_device_name(0)}")
if torch.cuda.get_device_name(0) != "NVIDIA RTX A6000":
    raise SystemExit(f"refusing to run on {torch.cuda.get_device_name(0)!r}")
# ----------------------------------------------------------------------------

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

PATHS = yaml.safe_load(open(ROOT / "configs/paths.yaml", encoding="utf-8"))
CFG = yaml.safe_load(open(ROOT / "configs/qa.yaml", encoding="utf-8"))
random.seed(CFG["seed"])

SYSTEM = (
    "You write evaluation data for an assistant that answers questions about the "
    "GlobalFoundries GF180MCU (0.18um) design rule manual. You receive ONE excerpt. "
    "Write question-answer pairs that can be answered from that excerpt ALONE.")

USER = """Excerpt (id {chunk_id}):
\"\"\"
{text}
\"\"\"

Write between {min_pairs} and {max_pairs} question-answer pairs. Rules:
- Every answer must be fully supported by the excerpt; do not use outside knowledge.
- Each question must be self-contained: name the layer/section and, when there
  is one, the rule number (e.g. "rule DN.2b"), because the reader will NOT see
  the excerpt.
- Prefer concrete facts: numeric limits with their units, conditions, which
  layer a rule applies to. When a value differs by voltage (3.3V vs 5V/6V),
  say which one the question asks about.
- Answers are short (one or two sentences) and copy numbers exactly, with units
  (dimensions are in µm unless the excerpt says otherwise).
- Write fewer pairs rather than vague or duplicate ones.

Return JSON only: {{"pairs": [{{"question": "...", "answer": "..."}}]}}"""


def load_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# =============================================================================
# 1. Generation
# =============================================================================
def load_dotenv(path=None):
    """Read KEY=value lines from the project's .env into os.environ.

    A variable already set in the shell wins over the file. Blank lines,
    # comments and an optional leading `export ` are allowed; surrounding
    quotes are stripped. No extra dependency (python-dotenv) needed.
    """
    path = Path(path) if path else ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.removeprefix("export ").split("=", 1)
        k, v = k.strip(), v.strip().strip("'\"")
        if k and v:
            os.environ.setdefault(k, v)


def make_client():
    load_dotenv()
    # strip(): a pasted key often carries a stray space or newline.
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise SystemExit("GROQ_API_KEY is not set. Put  GROQ_API_KEY=gsk_...  in "
                         f"{ROOT / '.env'}  (or export it in the shell).")
    import groq
    # max_retries=0: we do our own backoff so the waits are visible and tunable.
    client = groq.Groq(api_key=key, max_retries=0)
    try:
        available = sorted(m.id for m in client.models.list().data)
    except groq.AuthenticationError:
        raise SystemExit(
            f"Groq rejected GROQ_API_KEY (401 invalid key; it is {len(key)} chars, "
            f"starts with {key[:4]!r}). Check it is the current key from "
            "console.groq.com -> API Keys, then set it again.")
    if CFG["model"] not in available:
        raise SystemExit(f"model {CFG['model']!r} is not available on Groq.\n"
                         f"Available: {available}\nSet `model:` in configs/qa.yaml.")
    print(f"using Groq model {CFG['model']}")
    return client


def call_with_backoff(client, messages):
    """One chat completion, retrying rate-limit / transient errors."""
    import groq
    retryable = (groq.RateLimitError, groq.APIConnectionError,
                 groq.APITimeoutError, groq.InternalServerError)
    # Only reasoning models accept reasoning_effort; send it only when set.
    extra = {"reasoning_effort": CFG["reasoning_effort"]} if CFG.get("reasoning_effort") else {}
    for attempt in range(CFG["max_retries"] + 1):
        try:
            resp = client.chat.completions.create(
                model=CFG["model"], messages=messages,
                temperature=CFG["temperature"], max_tokens=CFG["max_tokens"],
                response_format={"type": "json_object"}, **extra)
            return resp.choices[0].message.content
        except retryable as e:
            if attempt == CFG["max_retries"]:
                raise
            wait = min(CFG["backoff_base"] ** (attempt + 1), CFG["backoff_max"])
            headers = getattr(getattr(e, "response", None), "headers", None) or {}
            if headers.get("retry-after"):
                try:
                    wait = max(wait, float(headers["retry-after"]))
                except ValueError:
                    pass
            print(f"    {type(e).__name__}; retry {attempt + 1}/{CFG['max_retries']} "
                  f"in {wait:.0f}s")
            time.sleep(wait)


def parse_pairs(raw):
    """Parse the model's JSON into a clean list of {question, answer}."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", raw or "", re.S)  # tolerate stray text
        data = json.loads(m.group(0)) if m else {}
    pairs = data.get("pairs", []) if isinstance(data, dict) else []
    out = []
    for p in pairs:
        if isinstance(p, dict):
            q, a = str(p.get("question", "")).strip(), str(p.get("answer", "")).strip()
            if q and a:
                out.append({"question": q, "answer": a})
    return out[:CFG["max_pairs"]]


def generate(chunks, progress_path):
    done = {r["chunk_id"] for r in load_jsonl(progress_path)}
    todo = [c for c in chunks if c["id"] not in done]
    print(f"{len(chunks)} chunks selected, {len(done & {c['id'] for c in chunks})} "
          f"already done, {len(todo)} to go")
    if not todo:
        return
    client = make_client()
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    for n, c in enumerate(todo, 1):
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": USER.format(
                        chunk_id=c["id"], text=c["text"],
                        min_pairs=CFG["min_pairs"], max_pairs=CFG["max_pairs"])}]
        import groq
        try:
            pairs = parse_pairs(call_with_backoff(client, messages))
        except groq.BadRequestError as e:
            # e.g. JSON mode rejected one malformed reply. Not saved, so the
            # next run of the script retries this chunk.
            print(f"[{n}/{len(todo)}] {c['id']}: skipped ({str(e)[:120]})")
            continue
        except Exception as e:  # out of retries (e.g. daily quota): stop cleanly
            print(f"\nstopping at chunk {c['id']}: {type(e).__name__}: {e}\n"
                  f"progress is saved; re-run the script later to resume.")
            raise SystemExit(1)
        if not pairs:
            # Usually a reply cut off by max_tokens (reasoning used the budget).
            # Not saved, so the next run retries this chunk instead of losing it.
            print(f"[{n}/{len(todo)}] {c['id']}: 0 pairs, not saved (raise max_tokens "
                  f"in configs/qa.yaml if this repeats)")
            time.sleep(CFG["sleep_between_calls"])
            continue
        # Append + flush immediately: this line is the resume checkpoint.
        with open(progress_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"chunk_id": c["id"], "model": CFG["model"],
                                "pairs": pairs}, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(todo)}] {c['id']}: {len(pairs)} pairs")
        time.sleep(CFG["sleep_between_calls"])


# =============================================================================
# 2. Split + review export
# =============================================================================
def split(chunks, progress_path, chunk_ids):
    by_id = {c["id"]: c for c in chunks}
    records = [r for r in load_jsonl(progress_path)
               if r["chunk_id"] in chunk_ids and r["pairs"]]
    if not records:
        raise SystemExit("no QA pairs yet; nothing to split")

    rng = random.Random(CFG["seed"])
    rng.shuffle(records)
    if CFG["test_prefer_numeric"]:
        # Stable sort keeps the shuffled order within each group.
        records.sort(key=lambda r: not any(re.search(r"\d", p["answer"])
                                           for p in r["pairs"]))

    max_test_chunks = max(1, int(len(records) * CFG["max_test_chunk_share"]))
    test, train, n_test = [], [], 0
    for r in records:
        if n_test < CFG["test_size"] and len(test) < max_test_chunks:
            test.append(r)
            n_test += len(r["pairs"])
        else:
            train.append(r)

    def flatten(rs):
        return [{"question": p["question"], "answer": p["answer"],
                 "source_chunk_id": r["chunk_id"]} for r in rs for p in r["pairs"]]

    train_rows, test_rows = flatten(train), flatten(test)
    # Restore a readable, deterministic order (corpus order) in the files.
    order = {c["id"]: i for i, c in enumerate(chunks)}
    train_rows.sort(key=lambda r: order[r["source_chunk_id"]])
    test_rows.sort(key=lambda r: order[r["source_chunk_id"]])

    overlap = {r["source_chunk_id"] for r in train_rows} & \
              {r["source_chunk_id"] for r in test_rows}
    assert not overlap, f"chunks in both splits: {overlap}"

    write_jsonl(ROOT / PATHS["train"], train_rows)
    write_jsonl(ROOT / PATHS["test"], test_rows)
    pd.DataFrame([{"question": r["question"], "answer": r["answer"],
                   "source_chunk_id": r["source_chunk_id"],
                   "source_text": by_id[r["source_chunk_id"]]["text"],
                   "correct (y/n)": "", "notes": ""} for r in test_rows]
                 ).to_csv(ROOT / PATHS["test_review"], index=False, encoding="utf-8")

    print(f"\ntrain: {len(train_rows)} questions from {len(train)} chunks")
    print(f"test:  {len(test_rows)} questions from {len(test)} chunks "
          f"(no chunk in both splits)")
    print(f"review sheet: {PATHS['test_review']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--limit", type=int, default=None,
                    help="only use the first N chunks (quick tests)")
    ap.add_argument("--split_only", action="store_true",
                    help="skip generation; re-split what is in the progress file")
    args = ap.parse_args()

    chunks = load_jsonl(ROOT / PATHS["chunks"])
    if not chunks:
        raise SystemExit("no chunks; run src/extract.py first")
    if args.limit:
        chunks = chunks[:args.limit]
    progress = ROOT / PATHS["qa_progress"]
    if not args.split_only:
        generate(chunks, progress)
    split(chunks, progress, {c["id"] for c in chunks})


if __name__ == "__main__":
    main()

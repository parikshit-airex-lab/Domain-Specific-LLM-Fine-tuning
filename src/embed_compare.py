"""
embed_compare.py -- which embedding model retrieves the right rule chunk?

What it does
  Indexes data/processed/chunks.jsonl as-is (no re-splitting) with
  rag_annotated.build_index(), once per embedding model in configs/embed.yaml.
  For each test question it retrieves the top chunks and finds the rank of the
  chunk the question was written from (source_chunk_id). Reports Recall@1/3/5
  per model, marks the best one, and prints it.

Inputs   configs/paths.yaml, configs/embed.yaml, data/processed/chunks.jsonl,
         data/qa/test.jsonl
Outputs  results/embed_compare.csv -- one row per model:
         model, query_prefix, passage_prefix, n_questions, recall@1, recall@3,
         recall@5, best  (evaluate_setups.py uses the row with best == True)

Run      python src/embed_compare.py
"""

# --- Server safety: set these BEFORE anything can import torch. -------------
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # count GPUs like nvidia-smi
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")        # 0 = RTX A6000
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))

import torch  # noqa: E402

if not torch.cuda.is_available():
    raise SystemExit("CUDA not available; expected the NVIDIA RTX A6000")
print(f"GPU: {torch.cuda.get_device_name(0)}")
if torch.cuda.get_device_name(0) != "NVIDIA RTX A6000":
    raise SystemExit(f"refusing to run on {torch.cuda.get_device_name(0)!r}")
# ----------------------------------------------------------------------------

import gc  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import rag_annotated as rag  # noqa: E402

PATHS = yaml.safe_load(open(ROOT / "configs/paths.yaml", encoding="utf-8"))
CFG = yaml.safe_load(open(ROOT / "configs/embed.yaml", encoding="utf-8"))
random.seed(CFG["seed"])
np.random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    chunks = load_jsonl(ROOT / PATHS["chunks"])
    test = load_jsonl(ROOT / PATHS["test"])
    # build_index() wants {id, text, source}; layer is already in the text.
    records = [{"id": c["id"], "text": c["text"], "source": c["source"]} for c in chunks]
    known = {c["id"] for c in chunks}
    missing = [t for t in test if t["source_chunk_id"] not in known]
    assert not missing, f"{len(missing)} test questions point at unknown chunks"
    ks = sorted(CFG["recall_at"])
    print(f"{len(records)} chunks, {len(test)} test questions\n")

    rows = []
    for m in CFG["models"]:
        print(f"=== {m['name']}")
        rag.build_index(records, model_name=m["name"],
                        query_prefix=m["query_prefix"],
                        passage_prefix=m["passage_prefix"])
        k_max = min(max(ks), len(records))
        hits = {k: 0 for k in ks}
        for t in test:
            ranked = [h["id"] for h, _ in rag.retrieve(t["question"], k=k_max)]
            rank = ranked.index(t["source_chunk_id"]) + 1 \
                if t["source_chunk_id"] in ranked else None
            for k in ks:
                hits[k] += rank is not None and rank <= k
        row = {"model": m["name"], "query_prefix": m["query_prefix"],
               "passage_prefix": m["passage_prefix"], "n_questions": len(test)}
        row.update({f"recall@{k}": hits[k] / len(test) for k in ks})
        rows.append(row)
        print("   " + "  ".join(f"R@{k}={row[f'recall@{k}']:.3f}" for k in ks) + "\n")
        # Free the encoder before loading the next one.
        rag.encoder = None
        gc.collect()
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    order = [f"recall@{CFG['best_by']}"] + [f"recall@{k}" for k in ks if k != CFG["best_by"]]
    best = df.sort_values(order, ascending=False, kind="stable").index[0]
    df["best"] = df.index == best
    out = ROOT / PATHS["embed_compare"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.drop(columns=["query_prefix", "passage_prefix"]).to_string(index=False))
    print(f"\nbest model: {df.loc[best, 'model']}  (by recall@{CFG['best_by']})")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

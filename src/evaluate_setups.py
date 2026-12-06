"""
evaluate_setups.py -- compare Base, Base+RAG, SFT and SFT+RAG on the held-out test set.

What it does
  Runs Qwen2.5-1.5B-Instruct (chat template, greedy decoding,
  max_new_tokens=256) on every test question in four setups:
    base      question only
    base_rag  rag_annotated.TEMPLATE with k retrieved chunks as context
              (embedding model = best row of results/embed_compare.csv;
              context formatted exactly as rag_annotated.answer() does)
    sft       base model + LoRA adapter, question only
    sft_rag   base model + LoRA adapter, same RAG prompt
  Citation markers such as [1], [2] are stripped from every answer before
  scoring, so chunk numbers are never read as rule values.

Metrics (per setup)
  exact_match         share of questions whose reference contains numbers for
                      which the answer states ALL reference values (units
                      normalised: "0.23 um" == "0.23 µm" == "0.23 micron";
                      nm/mm converted to µm)
  rougeL_f1           ROUGE-L F1 against the reference answer (rouge-score)
  hallucination_rate  share of questions where a non-abstaining answer states
                      a number that is neither in the reference nor in the
                      question. "I don't know" is NOT a hallucination.
  abstain_rate        share of answers that abstain (for context)

Inputs   configs/paths.yaml, configs/eval.yaml, configs/finetune.yaml,
         data/qa/test.jsonl, data/processed/chunks.jsonl,
         results/embed_compare.csv, checkpoints/.../adapter
Outputs  results/eval_outputs.jsonl  -- one line per (question, setup)
         results/eval_summary.csv    -- one row per setup

Run      python src/evaluate_setups.py
         python src/evaluate_setups.py --limit 3     # first 3 questions only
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

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402

import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from peft import PeftModel  # noqa: E402
from rouge_score import rouge_scorer  # noqa: E402
from transformers import (AutoModelForCausalLM, AutoTokenizer,  # noqa: E402
                          BitsAndBytesConfig, set_seed)

import rag_annotated as rag  # noqa: E402

PATHS = yaml.safe_load(open(ROOT / "configs/paths.yaml", encoding="utf-8"))
CFG = yaml.safe_load(open(ROOT / "configs/eval.yaml", encoding="utf-8"))
FT = yaml.safe_load(open(ROOT / "configs/finetune.yaml", encoding="utf-8"))
set_seed(CFG["seed"])


# =============================================================================
# Answer post-processing and metrics
# =============================================================================
CITATION = re.compile(r"\s*\[\d+(?:\s*[,\-–]\s*\d+)*\]")


def strip_citations(text):
    """'0.6 µm [2][3].' -> '0.6 µm.'  (chunk numbers are not rule values)"""
    return re.sub(r"[ \t]+([.,;:])", r"\1", CITATION.sub("", text)).strip()


# Unit spellings -> (canonical unit, factor to convert the value into it).
# Longest spellings first so "um2" wins over "um" and "microns" over "micron".
_UNITS = {
    "um2": (["µm²", "μm²", "um²", "µm2", "μm2", "um2", "µm^2", "μm^2", "um^2",
             "square microns", "square micron", "sq um", "sq. um"], 1.0),
    "um": (["micrometers", "micrometres", "micrometer", "micrometre",
            "microns", "micron", "µm", "μm", "um"], 1.0),
    "nm->um": (["nanometers", "nanometres", "nm"], 1e-3),
    "mm->um": (["millimeters", "millimetres", "mm"], 1e3),
    "mA/um": (["ma/µm", "ma/μm", "ma/um", "ma/micron"], 1.0),
    "mA": (["ma"], 1.0),
    "V": (["volts", "volt", "v"], 1.0),
    "C": (["deg c", "degc", "°c", "° c"], 1.0),
    "%": (["%", "percent"], 1.0),
}
_SPELLING = {}
for canon, (spellings, factor) in _UNITS.items():
    for s in spellings:
        _SPELLING[s.lower()] = (canon.split("->")[-1], factor)
_UNIT_RE = "|".join(re.escape(s) for s in sorted(_SPELLING, key=len, reverse=True))
# A number not glued to a word/identifier (skips "Metal1", "DN.2a"), with an
# optional unit right after it.
NUMBER = re.compile(
    rf"(?<![\w.])(\d+(?:\.\d+)?|\.\d+)(?:\s*({_UNIT_RE})(?![a-z0-9]))?", re.I)
# Rule numbers such as DN.2a, DF.1b, MT.30a, M1.1 -- their digits are names.
RULE_REF = re.compile(r"\b[A-Za-z][A-Za-z0-9_]*\.\d+[A-Za-z_]*\b")


def quantities(text):
    """Return [(value_in_canonical_unit, unit_or_'')] stated in text."""
    text = RULE_REF.sub(" ", text)
    out = []
    for m in NUMBER.finditer(text):
        value = float(m.group(1))
        unit, factor = _SPELLING.get((m.group(2) or "").lower(), ("", 1.0))
        out.append((value * factor, unit))
    return out


def same_quantity(a, b):
    """Values equal (relative tolerance) and units agree when both are given."""
    return (math.isclose(a[0], b[0], rel_tol=CFG["rel_tol"], abs_tol=1e-12)
            and (a[1] == b[1] or not a[1] or not b[1]))


def is_abstention(text):
    t = text.lower().replace("’", "'")
    return any(p in t for p in CFG["abstain_phrases"])


_ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def score(question, reference, prediction):
    """All per-answer metrics. `prediction` must already be citation-free."""
    ref_q, pred_q, q_q = quantities(reference), quantities(prediction), quantities(question)
    abstain = is_abstention(prediction)
    exact = (all(any(same_quantity(r, p) for p in pred_q) for r in ref_q)
             if ref_q else None)  # None = no numeric reference; not counted
    unsupported = [p for p in pred_q
                   if not any(same_quantity(p, r) for r in ref_q + q_q)]
    return {"numeric_reference": bool(ref_q),
            "exact_match": exact,
            "rougeL_f1": _ROUGE.score(reference, prediction)["rougeL"].fmeasure,
            "abstained": abstain,
            "hallucinated": (not abstain) and bool(unsupported),
            "unsupported_values": [f"{v:g}{(' ' + u) if u else ''}" for v, u in unsupported]}


# =============================================================================
# Prompts
# =============================================================================
def rag_prompt(question, k):
    """Same context format as rag_annotated.answer(), same TEMPLATE."""
    hits = rag.retrieve(question, k)
    context = "\n\n".join(
        f"[{i+1}] (source: {h['source']})\n{h['text']}"
        for i, (h, _) in enumerate(hits))
    return rag.TEMPLATE.format(context=context, question=question), [h["id"] for h, _ in hits]


@torch.no_grad()
def generate(model, tokenizer, prompts):
    """Greedy chat completions for a list of user prompts, in batches."""
    outputs = []
    for i in range(0, len(prompts), CFG["batch_size"]):
        batch = [tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}], tokenize=False,
                    add_generation_prompt=True)
                 for p in prompts[i:i + CFG["batch_size"]]]
        enc = tokenizer(batch, return_tensors="pt", padding=True,
                        add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, do_sample=False, max_new_tokens=CFG["max_new_tokens"],
                             pad_token_id=tokenizer.pad_token_id)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            outputs.append(tokenizer.decode(row, skip_special_tokens=True).strip())
        print(f"    {min(i + CFG['batch_size'], len(prompts))}/{len(prompts)}")
    return outputs


def load_best_embedder():
    path = ROOT / PATHS["embed_compare"]
    if not path.exists():
        raise SystemExit(f"{path.relative_to(ROOT)} missing; run src/embed_compare.py")
    df = pd.read_csv(path, keep_default_na=False)
    best = df[df["best"].astype(str) == "True"].iloc[0]
    return best["model"], best["query_prefix"], best["passage_prefix"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--limit", type=int, default=None,
                    help="only evaluate the first N test questions")
    args = ap.parse_args()

    with open(ROOT / PATHS["test"], encoding="utf-8") as f:
        test = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        test = test[:args.limit]
    print(f"{len(test)} test questions")

    # --- retrieval index (only if a RAG setup is requested)
    rag_inputs = {}
    if any(s.endswith("_rag") for s in CFG["setups"]):
        name, qp, pp = load_best_embedder()
        print(f"RAG embedder: {name}, k={CFG['rag_k']}")
        with open(ROOT / PATHS["chunks"], encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f if line.strip()]
        rag.build_index([{"id": c["id"], "text": c["text"], "source": c["source"]}
                         for c in chunks], model_name=name,
                        query_prefix=qp, passage_prefix=pp)
        for t in test:
            rag_inputs[t["question"]] = rag_prompt(t["question"], CFG["rag_k"])

    # --- model: one 4-bit base; the adapter is switched on/off per setup
    tokenizer = AutoTokenizer.from_pretrained(FT["base_model"], padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type=FT["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, FT["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=FT["bnb_4bit_use_double_quant"]) \
        if CFG["load_in_4bit"] else None
    model = AutoModelForCausalLM.from_pretrained(
        FT["base_model"], quantization_config=quant, dtype=torch.bfloat16,
        device_map={"": 0})
    adapter = ROOT / PATHS["adapter_dir"]
    if any(s.startswith("sft") for s in CFG["setups"]):
        if not adapter.exists():
            raise SystemExit(f"{adapter.relative_to(ROOT)} missing; run src/finetune.py")
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()

    records = []
    for setup in CFG["setups"]:
        print(f"=== {setup}")
        use_rag = setup.endswith("_rag")
        prompts = [rag_inputs[t["question"]][0] if use_rag else t["question"] for t in test]
        if setup.startswith("sft"):
            raw = generate(model, tokenizer, prompts)
        elif isinstance(model, PeftModel):
            with model.disable_adapter():   # plain base model
                raw = generate(model, tokenizer, prompts)
        else:
            raw = generate(model, tokenizer, prompts)
        for t, out in zip(test, raw):
            clean = strip_citations(out)
            records.append({
                "setup": setup, "question": t["question"], "reference": t["answer"],
                "source_chunk_id": t["source_chunk_id"],
                "retrieved_ids": rag_inputs[t["question"]][1] if use_rag else None,
                "raw_output": out, "answer": clean,
                **score(t["question"], t["answer"], clean)})

    out_path = ROOT / PATHS["eval_outputs"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    df = pd.DataFrame(records)
    summary = []
    for setup in CFG["setups"]:
        d = df[df["setup"] == setup]
        numeric = d[d["numeric_reference"]]
        summary.append({
            "setup": setup, "n_questions": len(d), "n_numeric": len(numeric),
            "exact_match": numeric["exact_match"].astype(float).mean() if len(numeric) else float("nan"),
            "rougeL_f1": d["rougeL_f1"].mean(),
            "hallucination_rate": d["hallucinated"].mean(),
            "abstain_rate": d["abstained"].mean()})
    summary = pd.DataFrame(summary)
    summary.to_csv(ROOT / PATHS["eval_summary"], index=False)
    print("\n" + summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nsaved {out_path.relative_to(ROOT)} and {PATHS['eval_summary']}")


if __name__ == "__main__":
    main()

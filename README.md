# Domain Specific LLM Fine-Tuning

> **Status:** work in progress. QA generation is still running, so the numbers
> in `results/` are from a 3-question smoke test and are **not** final results.

Turn GlobalFoundries' open-source **GF180MCU PDK design-rule manual** into a
supervised fine-tuning (SFT) dataset, fine-tune **Qwen2.5-1.5B-Instruct** with
LoRA (QLoRA, 4-bit), and measure whether fine-tuning, retrieval (RAG), or both
help a small model answer design-rule questions correctly.

Four setups are compared on the same held-out questions:

| Setup        | Model                       | Prompt                                              |
|--------------|-----------------------------|-----------------------------------------------------|
| **Base**     | Qwen2.5-1.5B-Instruct       | question only                                       |
| **Base+RAG** | Qwen2.5-1.5B-Instruct       | `rag_annotated.TEMPLATE` with top-k retrieved chunks |
| **SFT**      | base + LoRA adapter         | question only                                       |
| **SFT+RAG**  | base + LoRA adapter         | same RAG prompt                                     |

## Folder structure

```
domain-specific-llm-fine-tuning/
├── data/raw/            # sparse clone of google/gf180mcu-pdk (docs/ only)
├── data/processed/      # chunks.jsonl: cleaned rule chunks
├── data/qa/             # qa_progress.jsonl, train.jsonl, test.jsonl, test_review.csv
├── src/extract.py    # docs -> chunks
├── src/make_qa.py    # chunks -> QA pairs (Groq) -> train/test split
├── src/rag_annotated.py # annotated minimal RAG pipeline (shared module)
├── src/embed_compare.py
├── src/finetune.py
├── src/evaluate_setups.py
├── results/             # embed_compare.csv, eval_outputs.jsonl, eval_summary.csv
├── configs/             # paths.yaml + one YAML per script
├── checkpoints/         # LoRA checkpoints + final adapter (created by finetune.py, git-ignored)
├── requirements.txt     # all dependencies (minimum versions, upper bounds on the fine-tuning stack)
├── pyproject.toml       # package metadata only; makes rag_annotated importable
└── README.md
```

All paths live in `configs/paths.yaml`; every script's settings live in its
own YAML (`extract`, `qa`, `embed`, `finetune`, `eval`). Seeds are fixed (42).

## What each script does

**`extract.py`**: sparse-clones only `docs/` of the PDK repo and parses the
`.rst` pages in `docs/physical_verification/design_manual/`. Most rules are not
in the `.rst` text but in CSV files that `.. csv-table:: :file:` directives
pull in, so the script resolves those. It produces three kinds of chunk:
- **rule**: one per base rule (e.g. `DN.2a` + `DN.2b` -> `DN.2`), with the
  section title, the layer line, column labels such as `LAYOUT RULE (3.3V)` /
  `LAYOUT RULE (5V/6V)`, and a note that dimensions are in µm (section 3.1 of
  the manual).
- **table rows**: groups of rows from non-rule tables (layer/GDS map,
  current-density tables, device list, ...).
- **prose**: cleaned paragraphs, notes and formulas, cut at paragraph
  boundaries.

Output: `data/processed/chunks.jsonl` with `{id, layer, source, text}`
(858 chunks from the current docs).

**`make_qa.py`**: for each chunk, asks a Groq model (`configs/qa.yaml`,
default `openai/gpt-oss-120b`, verified against `client.models.list()`)
for 1-3 QA pairs answerable only from that chunk. The key is read from
`GROQ_API_KEY` (shell first, then the git-ignored `.env` file). Rate-limit errors are retried with exponential backoff
(honouring `Retry-After`). Every finished chunk is appended to
`qa_progress.jsonl`, so re-running resumes where it stopped. The split is by
source chunk: about 50 test questions, and no chunk appears in both splits.
Test chunks with numeric answers are preferred, because the numeric metrics
need them. `test_review.csv` puts question, answer and source text side by
side for manual checking.

**`rag_annotated.py`**: the annotated RAG pipeline. `build_index(records,
model_name, query_prefix, passage_prefix)` loads an encoder and embeds the
records. `retrieve(query, k)` returns `(chunk_dict, score)` pairs, and each
chunk dict includes `id`. Importing the module has no side effects.
`python src/rag_annotated.py` still runs the original interactive loop over a
`docs/` folder in the current directory.

**`embed_compare.py`**: indexes `chunks.jsonl` as-is with
`all-MiniLM-L6-v2`, `bge-small-en-v1.5` and `e5-small-v2` (with E5's
`query: ` / `passage: ` prefixes), then measures Recall@1/3/5 of each test
question's source chunk. Writes `results/embed_compare.csv` and marks the best
model (by Recall@5, ties broken by Recall@1, then Recall@3), which evaluate_setups.py uses.

**`finetune.py`**: QLoRA. Loads the base model in 4-bit NF4 with bfloat16
compute, adds LoRA (r=16, alpha=32, dropout 0.05, all attention and MLP
projections) and trains with TRL `SFTTrainer`. Examples are chats formatted by
the tokenizer's chat template, and the loss is on answer tokens only.
Hyperparameters are in `configs/finetune.yaml`. Only the LoRA adapter is saved
(`save_total_limit: 2`). `--max_steps N` runs a quick test.

**`evaluate_setups.py`**: runs the four setups with greedy decoding
(`max_new_tokens=256`). One 4-bit base model is used for all of them, with the
adapter switched off for Base and Base+RAG. RAG context is built exactly like
`rag_annotated.answer()` and uses `rag_annotated.TEMPLATE`. `--limit N`
evaluates the first N questions only.

## Metrics

Citation markers such as `[1]` or `[2][3]` are removed from every answer before
scoring, so chunk numbers are never mistaken for rule values. Rule numbers like
`DN.2a` are also ignored when extracting numbers.

1. **Exact match (numeric)**: over questions whose reference contains numbers,
   the share of answers that state every reference value. Units are
   normalised: `0.23 um` = `0.23 µm` = `0.23 μm` = `0.23 micron`, and nm/mm are
   converted to µm. A bare number matches any unit; two different units do
   not match.
2. **ROUGE-L F1**: `rouge-score`, with stemming, against the reference answer.
3. **Hallucination rate**: the share of answers that state a number found in
   neither the reference nor the question. Abstaining ("I don't know",
   "the context does not contain…") is **not** a hallucination. The phrase list
   is in `configs/eval.yaml`.

`eval_summary.csv` also reports `abstain_rate`. `eval_outputs.jsonl` keeps the
raw and cleaned answer, the retrieved chunk ids and the per-question scores.

## Running it (with uv)

uv uses its normal cache (`~/.cache/uv`), so packages already downloaded for
other projects are reused:

```bash
cd Domain-Specific-LLM-Fine-tuning
uv venv gf180_venv --python /usr/bin/python3   # uses the installed Python 3.13; nothing downloaded
source gf180_venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e .
```

Then run the pipeline in order:

```bash
python src/extract.py           # docs -> data/processed/chunks.jsonl
# put GROQ_API_KEY=gsk_... in .env (chmod 600, git-ignored)
python src/make_qa.py           # resumable; re-run after a quota stop
python src/embed_compare.py     # -> results/embed_compare.csv
python src/finetune.py          # -> checkpoints/.../adapter
python src/evaluate_setups.py   # -> results/eval_summary.csv
```

Quick tests: `make_qa.py --limit 3`, `finetune.py --max_steps 2`,
`evaluate_setups.py --limit 3`.

### Notes

- **GPU**: every script sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
  `CUDA_VISIBLE_DEVICES=0` before importing torch, then refuses to run unless
  the visible GPU is the **NVIDIA RTX A6000**. Models download to `.hf_cache/`
  (`HF_HOME`) inside the project.
- **Groq quota**: there are about 860 chunks, one request each. Free-tier
  limits are per model and include a daily cap (see console.groq.com ->
  Settings -> Limits), so a full run may need more than one day. Each day,
  re-run the same command; finished chunks are skipped.
- **Before embed_compare, finetune and evaluate_setups**, review `data/qa/test_review.csv` and fix or delete wrong
  test answers in `data/qa/test.jsonl`. Every metric is computed against
  these references.
- `python src/make_qa.py --split_only` re-creates the split from
  `qa_progress.jsonl` without calling the API.

## Acknowledgements and data sources

- **Design rules**: the GF180MCU design-rule manual from the
  [google/gf180mcu-pdk](https://github.com/google/gf180mcu-pdk) repository
  (`docs/physical_verification/design_manual/`), an open-source PDK by
  GlobalFoundries and Google, released under the Apache License 2.0.
  `src/extract.py` downloads it at run time. The cleaned excerpts in
  `data/processed/chunks.jsonl` and the QA pairs in `data/qa/` are derived
  from that manual and are shared under the same Apache 2.0 terms. GlobalFoundries and GF180MCU are trademarks of their
  owners; this project is not affiliated with or endorsed by them.
- **QA pairs**: generated from those documents by `openai/gpt-oss-120b`
  served through the [Groq API](https://groq.com).
- **Base model**: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
  by the Qwen team (Alibaba Cloud), Apache License 2.0.
- **Embedding models**: `sentence-transformers/all-MiniLM-L6-v2`,
  `BAAI/bge-small-en-v1.5`, `intfloat/e5-small-v2`.
- **Libraries**: Hugging Face Transformers, PEFT, TRL, bitsandbytes,
  sentence-transformers, rouge-score.

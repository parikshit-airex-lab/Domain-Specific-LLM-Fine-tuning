"""
finetune.py -- QLoRA fine-tune of Qwen2.5-1.5B-Instruct on the GF180 QA pairs.

What it does
  Loads the base model in 4-bit (bitsandbytes NF4, bfloat16 compute), attaches
  a LoRA adapter with PEFT, and trains it with TRL's SFTTrainer on
  data/qa/train.jsonl. Each example is a chat: user = question, assistant =
  answer, formatted with the tokenizer's own chat template. The loss is on
  the answer tokens only. Only the LoRA adapter is saved (no merged
  full-size weights).

Inputs   configs/paths.yaml, configs/finetune.yaml, data/qa/train.jsonl
Outputs  checkpoints/qwen2.5-1.5b-gf180/checkpoint-*   (at most save_total_limit)
         checkpoints/qwen2.5-1.5b-gf180/adapter/       (final adapter + tokenizer)

Run      python src/finetune.py
         python src/finetune.py --max_steps 2      # quick test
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
import sysconfig  # noqa: E402

import yaml  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig, prepare_model_for_kbit_training  # noqa: E402
from transformers import (AutoModelForCausalLM, AutoTokenizer,  # noqa: E402
                          BitsAndBytesConfig, set_seed)
from trl import SFTConfig, SFTTrainer  # noqa: E402

PATHS = yaml.safe_load(open(ROOT / "configs/paths.yaml", encoding="utf-8"))
CFG = yaml.safe_load(open(ROOT / "configs/finetune.yaml", encoding="utf-8"))
set_seed(CFG["seed"])  # python, numpy and torch

# SFTTrainer computes the loss with a Triton kernel. The first time a Triton
# kernel runs, Triton compiles a small C helper, which needs the Python headers
# (Python.h). The system Python 3.13 here has none (they come with the
# python3.13-dev package, which needs sudo). TRL has an official pure-PyTorch
# version of the same kernel for devices without Triton; switch to it only
# when the headers are missing.
if not Path(sysconfig.get_paths()["include"], "Python.h").exists():
    import trl.kernels.chunked_logprob as _chunked_logprob
    _chunked_logprob._TRITON_AVAILABLE = False
    print("Python.h not found: using TRL's PyTorch loss kernel instead of Triton")


def load_train():
    with open(ROOT / PATHS["train"], encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise SystemExit("train.jsonl is empty; run src/make_qa.py first")
    # Conversational prompt/completion format: SFTTrainer applies the
    # tokenizer's chat template and masks the prompt out of the loss.
    return Dataset.from_list([
        {"prompt": [{"role": "user", "content": r["question"]}],
         "completion": [{"role": "assistant", "content": r["answer"]}]}
        for r in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--max_steps", type=int, default=-1,
                    help="stop after N optimizer steps (quick tests); -1 = full run")
    args = ap.parse_args()

    train = load_train()
    print(f"{len(train)} training examples")

    tokenizer = AutoTokenizer.from_pretrained(CFG["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=CFG["load_in_4bit"],
        bnb_4bit_quant_type=CFG["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, CFG["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=CFG["bnb_4bit_use_double_quant"])
    model = AutoModelForCausalLM.from_pretrained(
        CFG["base_model"], quantization_config=bnb, dtype=torch.bfloat16,
        device_map={"": 0})
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=CFG["gradient_checkpointing"])

    lora = LoraConfig(r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"],
                      lora_dropout=CFG["lora_dropout"],
                      target_modules=CFG["target_modules"],
                      bias="none", task_type="CAUSAL_LM")

    out_dir = ROOT / PATHS["checkpoint_dir"]
    sft = SFTConfig(
        output_dir=str(out_dir),
        seed=CFG["seed"],
        data_seed=CFG["seed"],
        learning_rate=CFG["learning_rate"],
        num_train_epochs=CFG["num_train_epochs"],
        max_steps=args.max_steps,
        per_device_train_batch_size=CFG["per_device_train_batch_size"],
        gradient_accumulation_steps=CFG["gradient_accumulation_steps"],
        max_length=CFG["max_seq_length"],
        # transformers 5 dropped warmup_ratio; a float in [0, 1) passed as
        # warmup_steps is read as a ratio of the total training steps.
        warmup_steps=float(CFG["warmup_ratio"]),
        lr_scheduler_type=CFG["lr_scheduler_type"],
        gradient_checkpointing=CFG["gradient_checkpointing"],
        completion_only_loss=CFG["completion_only_loss"],
        bf16=True,
        logging_steps=CFG["logging_steps"],
        save_strategy=CFG["save_strategy"],
        save_total_limit=CFG["save_total_limit"],
        save_only_model=True,      # no optimizer state in checkpoints
        report_to="none")

    trainer = SFTTrainer(model=model, args=sft, train_dataset=train,
                         processing_class=tokenizer, peft_config=lora)
    trainer.model.print_trainable_parameters()
    trainer.train()

    # With a PEFT model, save_model() writes only the adapter
    # (adapter_config.json + adapter_model.safetensors), plus the tokenizer.
    adapter_dir = ROOT / PATHS["adapter_dir"]
    trainer.save_model(str(adapter_dir))
    print(f"saved LoRA adapter to {adapter_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

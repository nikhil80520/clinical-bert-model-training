"""
Qwen3.5-4B — Claude Opus 4.6 Reasoning Distillation SFT
=========================================================
Inspired by: hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled

Datasets (same as reference run):
  - nohurry/Opus-4.6-Reasoning-3000x-filtered   → 3,000 samples
  - Jackrong/Qwen3.5-reasoning-700x              → 700   samples
  - Roman1111111/claude-opus-4.6-10000x          → 5,000 samples (capped)
    ↳ fallback: hesamation/Claude-Opus-4.6-Reasoning-Distilled

Training config (adapted for 4B, A10G 22GB):
  - LoRA r=16, alpha=16, attention-only (same spirit as reference)
  - MAX_SEQ = 8192 (reference used 8192 dataset tokens, 32768 model ctx)
  - EPOCHS = 2
  - Effective batch = 16 (batch=2, grad_accum=8)
  - Response-only masking (labels masked on system+user tokens)
  - No truncation — long samples split into chunks

Run: python3 train_qwen3_5_4b.py
"""

import os, multiprocessing, torch
from itertools import chain
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer
from unsloth import FastModel
from trl import SFTTrainer, SFTConfig

# ── Env ───────────────────────────────────────────────────────
HF_HOME = os.environ.get("HF_HOME", "/app/.huggingface_cache")
os.environ["HF_HOME"]           = HF_HOME
os.environ["HF_DATASETS_CACHE"] = f"{HF_HOME}/datasets"
os.makedirs(HF_HOME, exist_ok=True)

# ── WandB ─────────────────────────────────────────────────────
if os.environ.get("WANDB_API_KEY"):
    import wandb
    wandb.login(key=os.environ["WANDB_API_KEY"])
    REPORT = "wandb"
    print("WandB enabled")
else:
    os.environ["WANDB_DISABLED"] = "true"
    REPORT = "none"

# ── Config ─────────────────────────────────────────────────────
MODEL_ID   = "Qwen/Qwen3.5-4B"
MAX_SEQ    = 4096
EPOCHS     = 2
LR         = 2e-4
BATCH      = 2
GRAD_ACCUM = 8
OUTPUT     = "./output/qwen3_5_4b_claude_distill"
NUM_PROC   = multiprocessing.cpu_count()
IGNORE_IDX = -100
MIN_TRAIN  = 10

OPUS_FILTERED_SAMPLES  = 3_000
QWEN_REASONING_SAMPLES = 700
CLAUDE_OPUS_SAMPLES    = 5_000

os.makedirs(OUTPUT, exist_ok=True)

# ── System prompt ──────────────────────────────────────────────
SYSTEM = (
    "You are a helpful and harmless assistant. "
    "You are Qwen, made by Alibaba Cloud. "
    "Think carefully inside <think> tags before giving your final answer."
)

# ── Step 1: Load tokenizer only ────────────────────────────────
print(f"\nLoading tokenizer from {MODEL_ID} ...")
fast_tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

# ── Step 2: Load datasets ──────────────────────────────────────
print("\nLoading datasets...")

# Dataset 1: nohurry/Opus-4.6-Reasoning-3000x-filtered
# Columns: id, problem, thinking, solution, difficulty, category, timestamp, hash
ds1_raw = load_dataset("nohurry/Opus-4.6-Reasoning-3000x-filtered", split="train")
print(f"  nohurry columns: {ds1_raw.column_names}")
ds1_raw = ds1_raw.shuffle(seed=42).select(range(min(OPUS_FILTERED_SAMPLES, len(ds1_raw))))

# Dataset 2: Jackrong/Qwen3.5-reasoning-700x
# Columns: id, conversation, input, output, domain, meta
ds2_raw = load_dataset("Jackrong/Qwen3.5-reasoning-700x", split="train")
print(f"  Jackrong columns: {ds2_raw.column_names}")
ds2_raw = ds2_raw.shuffle(seed=42).select(range(min(QWEN_REASONING_SAMPLES, len(ds2_raw))))

# Dataset 3: Roman1111111/claude-opus-4.6-10000x
# Uses 'Json' feature type — unsupported in older datasets versions.
# Falls back to hesamation/Claude-Opus-4.6-Reasoning-Distilled automatically.

# ── Dataset 3: Roman1111111 with automatic fallback ──────────
# ── Dataset 3: Roman1111111 with Schema-Bypass ────────────────
try:
    print("  Attempting to load Roman1111111 (bypassing Json schema)...")
    # Using 'data_files' pulls raw parquet, skipping the 'Json' type error
    ds3_raw = load_dataset(
        "Roman1111111/claude-opus-4.6-10000x", 
        data_files="**/*.parquet", 
        split="train"
    )
    DS3_NAME = "Roman1111111"
except Exception as e:
    print(f"  Roman dataset still failed: {e}")
    # Fallback to a verified reasoning dataset if Roman is totally offline
    print("  Falling back to LEGENDQ/Claude-Opus-4.6-Reasoning-Dataset...")
    ds3_raw = load_dataset("LEGENDQ/Claude-Opus-4.6-Reasoning-Dataset", split="train")
    DS3_NAME = "LEGENDQ"

print(f"  {DS3_NAME} columns: {ds3_raw.column_names}")
ds3_raw = ds3_raw.shuffle(seed=42).select(range(min(CLAUDE_OPUS_SAMPLES, len(ds3_raw))))
# ── Normalize all datasets to {input, output} ─────────────────
def normalize(ds, name=""):
    cols = ds.column_names

    # ── nohurry: problem → input, thinking+solution → output ──
    if "problem" in cols and "thinking" in cols and "solution" in cols:
        def merge_nohurry(ex):
            return {
                "input":  ex["problem"],
                "output": f"<think>\n{ex['thinking']}\n</think>\n\n{ex['solution']}",
            }
        ds = ds.map(merge_nohurry, remove_columns=cols, num_proc=NUM_PROC, desc=f"Normalizing {name}")
        print(f"  {name}: used problem+thinking+solution columns")
        return ds

    # ── conversations list-of-dicts format ────────────────────
    conv_col = next((c for c in ["conversations", "conversation"] if c in cols), None)
    if conv_col and "input" not in cols:
        def extract_conv(ex):
            convs = ex[conv_col]
            # Handle both dicts and already-extracted strings
            if convs and isinstance(convs[0], dict):
                user_msgs = [c["value"] for c in convs if c.get("from") in ("human", "user")]
                asst_msgs = [c["value"] for c in convs if c.get("from") in ("gpt", "assistant")]
            else:
                user_msgs, asst_msgs = [], []
            return {
                "input":  user_msgs[0] if user_msgs else "",
                "output": asst_msgs[0] if asst_msgs else "",
            }
        ds = ds.map(extract_conv, remove_columns=cols, num_proc=NUM_PROC, desc=f"Extracting {name} convs")
        print(f"  {name}: extracted from {conv_col} column")
        return ds

    # ── Generic: detect input/output column names ──────────────
    input_key  = next((c for c in ["input", "prompt", "question", "instruction"] if c in cols), cols[0])
    output_key = next((c for c in ["output", "response", "answer", "completion"] if c in cols), cols[1])

    keep = {}
    if input_key  != "input":  keep[input_key]  = "input"
    if output_key != "output": keep[output_key] = "output"
    if keep:
        ds = ds.rename_columns(keep)
    extra = [c for c in ds.column_names if c not in ("input", "output")]
    if extra:
        ds = ds.remove_columns(extra)
    print(f"  {name}: mapped '{input_key}' → input, '{output_key}' → output")
    return ds

ds1 = normalize(ds1_raw, "nohurry")
ds2 = normalize(ds2_raw, "Jackrong")
ds3 = normalize(ds3_raw, DS3_NAME)

raw = concatenate_datasets([ds1, ds2, ds3]).shuffle(seed=42)
print(f"\n  Total merged samples: {len(raw):,}")

# ── Step 3: Distribution check ─────────────────────────────────
print("\nChecking token length distribution...")

def measure_length(ex):
    msgs = [
        {"role": "system",    "content": SYSTEM},
        {"role": "user",      "content": ex["input"]},
        {"role": "assistant", "content": ex["output"]},
    ]
    text = fast_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    return {"length": len(fast_tok(text, truncation=False)["input_ids"])}

len_ds  = raw.map(measure_length, num_proc=NUM_PROC, desc="Measuring lengths")
lengths = sorted(len_ds["length"])
N       = len(lengths)

p50 = lengths[int(N * 0.50)]
p90 = lengths[int(N * 0.90)]
p95 = lengths[int(N * 0.95)]
p99 = lengths[int(N * 0.99)]

print(f"\n  p50={p50}  p90={p90}  p95={p95}  p99={p99}  max={lengths[-1]}")
for seq in [2048, 4096, 8192]:
    pct = sum(1 for l in lengths if l <= seq) / N * 100
    print(f"  MAX_SEQ={seq} → {pct:.1f}% fit without splitting")

print(f"\n  Using MAX_SEQ={MAX_SEQ} — samples above this will be split into chunks (zero waste)")

del fast_tok

# ── Step 4: Load model ─────────────────────────────────────────
print(f"\nLoading {MODEL_ID} with MAX_SEQ={MAX_SEQ}...")
model, tokenizer = FastModel.from_pretrained(
    model_name          = MODEL_ID,
    max_seq_length      = MAX_SEQ,
    load_in_4bit        = True,
    attn_implementation = "sdpa",
)
_tok = getattr(tokenizer, "tokenizer", tokenizer)

model = FastModel.get_peft_model(
    model,
    r = 16, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 16,
    lora_dropout = 0, # Supports any, but = 0 is optimized
    bias = "none",    # Supports any, but = "none" is optimized
    # [NEW] Add these two lines to satisfy the 2026 Unsloth loader:
    finetune_language_layers = True,
    finetune_vision_layers   = False, 
    use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
    random_state = 3407,
    use_rslora = False,  # We support rank stabilized LoRA
    loftq_config = None, # And LoftQ
)
model.print_trainable_parameters()

# ── Step 5: Format ─────────────────────────────────────────────
def fmt(ex):
    msgs_full = [
        {"role": "system",    "content": SYSTEM},
        {"role": "user",      "content": str(ex["input"])},
        {"role": "assistant", "content": str(ex["output"])},
    ]
    msgs_prefix = [
        {"role": "system", "content": SYSTEM},
        {"role": "user",   "content": str(ex["input"])},
    ]
    full   = tokenizer.apply_chat_template(msgs_full,   tokenize=False, add_generation_prompt=False)
    prefix = tokenizer.apply_chat_template(msgs_prefix, tokenize=False, add_generation_prompt=True)
    return {"text": full, "prefix": prefix}

# ── Step 6: Tokenise + response-only masking + split ──────────
def tokenize_and_split(batch):
    full_enc   = _tok(batch["text"],   truncation=False)
    prefix_enc = _tok(batch["prefix"], truncation=False)

    all_ids, all_mask, all_labels = [], [], []

    for full_ids, prefix_ids in zip(full_enc["input_ids"], prefix_enc["input_ids"]):
        prefix_len = len(prefix_ids)
        total_len  = len(full_ids)

        lbl = [IGNORE_IDX] * prefix_len + full_ids[prefix_len:]

        if total_len <= MAX_SEQ:
            all_ids.append(full_ids)
            all_mask.append([1] * total_len)
            all_labels.append(lbl)
        else:
            for start in range(0, total_len, MAX_SEQ):
                end        = min(start + MAX_SEQ, total_len)
                chunk_ids  = full_ids[start:end]
                chunk_lbl  = lbl[start:end]
                trainable  = sum(1 for l in chunk_lbl if l != IGNORE_IDX)
                if trainable < MIN_TRAIN:
                    continue
                all_ids.append(chunk_ids)
                all_mask.append([1] * len(chunk_ids))
                all_labels.append(chunk_lbl)

    return {"input_ids": all_ids, "attention_mask": all_mask, "labels": all_labels}

# ── Step 7: Pack into uniform MAX_SEQ blocks ──────────────────
def pack(examples):
    ids  = list(chain(*examples["input_ids"]))
    mask = list(chain(*examples["attention_mask"]))
    lbls = list(chain(*examples["labels"]))
    total = (len(ids) // MAX_SEQ) * MAX_SEQ
    ids, mask, lbls = ids[:total], mask[:total], lbls[:total]
    return {
        "input_ids":      [ids [i:i+MAX_SEQ] for i in range(0, total, MAX_SEQ)],
        "attention_mask": [mask[i:i+MAX_SEQ] for i in range(0, total, MAX_SEQ)],
        "labels":         [lbls[i:i+MAX_SEQ] for i in range(0, total, MAX_SEQ)],
    }

# ── Build dataset ──────────────────────────────────────────────
print("\nProcessing dataset...")

ds = raw.map(fmt, remove_columns=raw.column_names, num_proc=NUM_PROC, desc="Formatting")
ds = ds.map(
    tokenize_and_split,
    batched=True, batch_size=500,
    remove_columns=["text", "prefix"],
    num_proc=NUM_PROC,
    desc="Tokenising + masking + splitting",
)
ds = ds.map(
    pack,
    batched=True, batch_size=len(ds),
    remove_columns=ds.column_names,
    desc="Packing",
)

print(f"\n  Final packed chunks: {len(ds):,} x {MAX_SEQ} tokens")

# ── Sanity check ───────────────────────────────────────────────
sample_lbl = ds[0]["labels"]
non_masked = sum(1 for l in sample_lbl if l != IGNORE_IDX)
print(f"  Sanity — chunk 0: {non_masked}/{MAX_SEQ} tokens trainable (assistant only)")
if non_masked == 0:
    raise RuntimeError("All labels masked in chunk 0 — check chat template / prefix detection!")

# ── Train ──────────────────────────────────────────────────────
total_steps = (len(ds) // (BATCH * GRAD_ACCUM)) * EPOCHS
print(f"\nTraining Qwen3.5-4B Claude Opus Reasoning Distillation...")
print(f"  Chunks       : {len(ds):,}")
print(f"  Effective BS : {BATCH * GRAD_ACCUM}")
print(f"  Total steps  : {total_steps}")
print(f"  Epochs       : {EPOCHS}")

trainer = SFTTrainer(
    model         = model,
    tokenizer     = tokenizer,
    train_dataset = ds,
    args = SFTConfig(
        output_dir                  = OUTPUT,
        num_train_epochs            = EPOCHS,
        per_device_train_batch_size = BATCH,
        gradient_accumulation_steps = GRAD_ACCUM,
        learning_rate               = LR,
        warmup_steps                = 50,
        lr_scheduler_type           = "cosine",
        bf16                        = torch.cuda.is_bf16_supported(),
        fp16                        = not torch.cuda.is_bf16_supported(),
        logging_steps               = 10,
        save_steps                  = 100,
        save_total_limit            = 2,
        packing                     = False,
        optim                       = "adamw_8bit",
        weight_decay                = 0.01,
        max_grad_norm               = 1.0,
        seed                        = 42,
        remove_unused_columns       = False,
        dataloader_num_workers      = 0,
        dataloader_pin_memory       = True,
        report_to                   = REPORT,
        run_name                    = "qwen3_5_4b_claude_opus_distill",
    ),
)

trainer.train()
print(f"\nTraining done!")

# ── Save ───────────────────────────────────────────────────────
lora_path   = f"{OUTPUT}/lora"
merged_path = f"{OUTPUT}/merged"

model.save_pretrained(lora_path)
tokenizer.save_pretrained(lora_path)
print(f"LoRA adapter saved → {lora_path}")

print("\nMerging LoRA into base model...")
model.save_pretrained_merged(merged_path, tokenizer, save_method="merged_16bit")
print(f"Merged model saved → {merged_path}")

print("\nDone! Next steps:")
print("  1. Convert to GGUF: python3 llama.cpp/convert_hf_to_gguf.py", merged_path)
print("  2. Quantize:        ./llama.cpp/llama-quantize merged.gguf q4_k_m.gguf Q4_K_M")
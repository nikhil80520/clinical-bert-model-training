import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
from torch.utils.data import DataLoader, Dataset, Subset
from sklearn.metrics import f1_score, precision_score, recall_score
import torch.nn as nn
from collections import Counter
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import wandb

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN   = 4096
TOP_N     = 200
BATCH     = 2
GRAD_ACC  = 8
EPOCHS    = 5
LR        = 2e-5

QUICK_EVAL_EVERY = 5000
QUICK_VAL_SIZE   = 1000
CHECKPOINT_PATH  = "latest_checkpoint.pt"
BEST_MODEL_PATH  = "best_bioclinical_modernbert.pt"

# 🔥 MODEL_NAME must be defined BEFORE wandb.init()
MODEL_NAME = "Simonlee711/Clinical_ModernBERT"

# ── WandB Init ────────────────────────────────────────────────────────
wandb.init(
    project="mimic-icd-coding",
    name="clinical-modernbert-200",
    config={
        "model": MODEL_NAME,
        "max_len": MAX_LEN,
        "top_n": TOP_N,
        "batch_size": BATCH,
        "grad_acc": GRAD_ACC,
        "epochs": EPOCHS,
        "lr": LR,
        "effective_batch": BATCH * GRAD_ACC,
    }
)

print(f"Device  : {DEVICE}")
print(f"GPU     : {torch.cuda.get_device_name(0)}")
print(f"VRAM    : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"Tokens  : {MAX_LEN}")

# ── Dataset ───────────────────────────────────────────────────────────
print("\nLoading MIMIC ICD dataset...")
raw = load_dataset("rntc/mimic-icd-visit")

code_counter = Counter()
for ex in raw["train"]:
    for c in ex["icd_code"]:
        code_counter[c.strip()] += 1

top_codes = [c for c, _ in code_counter.most_common(TOP_N)]
code2idx  = {c: i for i, c in enumerate(top_codes)}

total_labels = sum(
    1 for ex in raw["train"]
    for c in ex["icd_code"] if c.strip() in code2idx
)
all_labels = sum(len(ex["icd_code"]) for ex in raw["train"])
print(f"Top {TOP_N} codes cover: {total_labels/all_labels*100:.1f}% of all labels")
print(f"Most common: {top_codes[:10]}")

# ── Tokenizer ─────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# ── Dataset class ─────────────────────────────────────────────────────
class ICDDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ex   = self.data[idx]
        note = ex["cleaned_text"]

        enc = tokenizer(
            note,
            max_length     = MAX_LEN,
            truncation     = True,
            padding        = "max_length",
            return_tensors = "pt",
        )

        label = torch.zeros(TOP_N)
        for c in ex["icd_code"]:
            c = c.strip()
            if c in code2idx:
                label[code2idx[c]] = 1.0

        return {
            "input_ids":      enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels":         label,
        }

train_ds = ICDDataset(raw["train"])
val_ds   = ICDDataset(raw["validation"])
test_ds  = ICDDataset(raw["test"])

train_loader = DataLoader(
    train_ds, batch_size=BATCH, shuffle=True,
    num_workers=2, pin_memory=True
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH, shuffle=False,
    num_workers=2, pin_memory=True
)
test_loader = DataLoader(
    test_ds, batch_size=BATCH, shuffle=False,
    num_workers=2, pin_memory=True
)

quick_val_subset = Subset(val_ds, range(min(QUICK_VAL_SIZE, len(val_ds))))
quick_val_loader = DataLoader(
    quick_val_subset, batch_size=BATCH, shuffle=False,
    num_workers=2, pin_memory=True
)

print(f"\nTrain: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
print(f"Quick val subset: {len(quick_val_subset)} examples")

# ── pos_weight ────────────────────────────────────────────────────────
print("\nCalculating pos_weight...")
pos_counts = np.zeros(TOP_N, dtype=np.float64)
neg_counts = np.zeros(TOP_N, dtype=np.float64)

for ex in raw["train"]:
    vec = np.zeros(TOP_N)
    for c in ex["icd_code"]:
        c = c.strip()
        if c in code2idx:
            vec[code2idx[c]] = 1.0
    pos_counts += vec
    neg_counts += (1.0 - vec)

pos_weight_np = neg_counts / (pos_counts + 1e-6)
pos_weight_np = np.clip(pos_weight_np, 1.0, 25.0)
pos_weight = torch.tensor(pos_weight_np, dtype=torch.float32).to(DEVICE)

print(f"  Pos weight range: {pos_weight.min():.2f} - {pos_weight.max():.2f}")
print(f"  Median pos weight: {pos_weight.median():.2f}")

wandb.log({"pos_weight/min": pos_weight.min().item(),
           "pos_weight/max": pos_weight.max().item(),
           "pos_weight/median": pos_weight.median().item()})

# ── Model ─────────────────────────────────────────────────────────────
class ICDBioClinicalModernBERT(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder    = AutoModel.from_pretrained(MODEL_NAME)
        self.dropout    = nn.Dropout(0.1)
        self.encoder.gradient_checkpointing_enable()

        hidden = self.encoder.config.hidden_size
        self.label_attn = nn.Linear(hidden, TOP_N)
        self.classifier = nn.Linear(hidden, TOP_N)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(
            input_ids      = input_ids,
            attention_mask = attention_mask,
        )
        token_repr = out.last_hidden_state
        attn_weights = torch.softmax(self.label_attn(token_repr), dim=1)
        label_repr = torch.bmm(
            attn_weights.transpose(1, 2),
            token_repr
        )
        label_repr = self.dropout(label_repr)
        logits = (self.classifier.weight * label_repr).sum(-1) + self.classifier.bias
        return logits

model = ICDBioClinicalModernBERT().to(DEVICE)

wandb.watch(model, log="all", log_freq=500)

scaler = torch.amp.GradScaler('cuda')

total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nTotal params    : {total_params:,}")
print(f"Trainable params: {trainable_params:,}")

# ── Optimizer + Scheduler ─────────────────────────────────────────────
optimizer = torch.optim.AdamW(
    model.parameters(), lr=LR, weight_decay=0.01
)
scheduler = CosineAnnealingLR(
    optimizer, T_max=EPOCHS * len(train_loader)
)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

# ── Metrics ───────────────────────────────────────────────────────────
def compute_metrics(all_preds, all_labels):
    P = np.vstack(all_preds)
    T = np.vstack(all_labels)
    micro_f1   = f1_score(T, P, average="micro",  zero_division=0)
    macro_f1   = f1_score(T, P, average="macro",  zero_division=0)
    micro_prec = precision_score(T, P, average="micro", zero_division=0)
    micro_rec  = recall_score(T, P, average="micro",    zero_division=0)
    return micro_f1, macro_f1, micro_prec, micro_rec

def top_k_recall(logits, labels, k_list=[5, 10, 20, 50]):
    probs = torch.sigmoid(logits)
    results = {}
    for k in k_list:
        top_k_idx = torch.topk(probs, min(k, probs.size(1)), dim=-1).indices
        batch_recalls = []
        for i in range(labels.size(0)):
            true_idx = torch.where(labels[i] == 1.0)[0]
            if len(true_idx) == 0:
                continue
            hits = len(set(top_k_idx[i].cpu().tolist()) & set(true_idx.cpu().tolist()))
            batch_recalls.append(hits / len(true_idx))
        results[f"R@{k}"] = np.mean(batch_recalls) if batch_recalls else 0.0
    return results

# ── Quick evaluate ────────────────────────────────────────────────────
def quick_evaluate(loader, device):
    model.eval()
    all_preds, all_labels = [], []
    all_logits, all_labs_tensor = [], []
    
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labs = batch["labels"].to(device)
            with torch.amp.autocast('cuda'):
                logits = model(ids, mask)
            preds = (torch.sigmoid(logits) > 0.5).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labs.cpu().numpy())
            all_logits.append(logits.cpu())
            all_labs_tensor.append(labs.cpu())
    
    model.train()
    micro_f1, macro_f1, micro_prec, micro_rec = compute_metrics(all_preds, all_labels)
    
    all_logits_cat = torch.cat(all_logits, dim=0)
    all_labs_cat = torch.cat(all_labs_tensor, dim=0)
    rk = top_k_recall(all_logits_cat, all_labs_cat, k_list=[5, 10, 20, 50])
    
    return {
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "precision": micro_prec,
        "recall": micro_rec,
        **rk,
    }

# ── Full evaluate ─────────────────────────────────────────────────────
def evaluate(loader, split_name="Val"):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0

    pbar = tqdm(loader, desc=f"  {split_name}", leave=False, ncols=100)

    with torch.no_grad():
        for batch in pbar:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            labs = batch["labels"].to(DEVICE)

            with torch.amp.autocast('cuda'):
                logits = model(ids, mask)
                loss   = criterion(logits, labs)

            total_loss += loss.item()
            preds = (torch.sigmoid(logits) > 0.5).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labs.cpu().numpy())

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    pbar.close()
    micro_f1, macro_f1, micro_prec, micro_rec = compute_metrics(all_preds, all_labels)

    print(f"\n  {split_name} Results:")
    print(f"    Loss      : {total_loss/len(loader):.4f}")
    print(f"    Micro F1  : {micro_f1:.4f}")
    print(f"    Macro F1  : {macro_f1:.4f}")
    print(f"    Precision : {micro_prec:.4f}")
    print(f"    Recall    : {micro_rec:.4f}")
    return micro_f1, total_loss/len(loader)

# ── Training ──────────────────────────────────────────────────────────
print("\n" + "="*60)
print(f"BioClinical ModernBERT — ICD Coding")
print(f"Max tokens: {MAX_LEN} | Top codes: {TOP_N} | Epochs: {EPOCHS}")
print("="*60)

best_f1 = 0.0
global_step = 0
start_epoch = 0

if os.path.exists(CHECKPOINT_PATH):
    print(f"\n🔁 Resuming from {CHECKPOINT_PATH}...")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    scheduler.load_state_dict(checkpoint["scheduler_state"])
    scaler.load_state_dict(checkpoint["scaler_state"])
    start_epoch = checkpoint["epoch"] + 1
    best_f1 = checkpoint["best_f1"]
    global_step = checkpoint["global_step"]
    print(f"   Resumed at Epoch {start_epoch+1}, Step {global_step}, Best F1: {best_f1:.4f}")

for epoch in range(start_epoch, EPOCHS):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    train_preds, train_labels = [], []
    last_quick_f1 = 0.0
    last_train_f1 = 0.0
    last_r_at_20 = 0.0

    pbar = tqdm(
        enumerate(train_loader),
        total=len(train_loader),
        desc=f"Epoch {epoch+1}/{EPOCHS}",
        ncols=130,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}"
    )

    for step, batch in pbar:
        ids  = batch["input_ids"].to(DEVICE)
        mask = batch["attention_mask"].to(DEVICE)
        labs = batch["labels"].to(DEVICE)

        with torch.amp.autocast('cuda'):
            logits = model(ids, mask)
            loss   = criterion(logits, labs) / GRAD_ACC

        scaler.scale(loss).backward()

        if (step + 1) % GRAD_ACC == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * GRAD_ACC
        global_step += 1

        with torch.no_grad():
            preds = (torch.sigmoid(logits) > 0.5).cpu().numpy()
            train_preds.append(preds)
            train_labels.append(labs.cpu().numpy())

        if step % 500 == 0 and step > 0:
            last_train_f1 = f1_score(
                np.vstack(train_labels), np.vstack(train_preds),
                average="micro", zero_division=0
            )
            with torch.no_grad():
                rk = top_k_recall(logits, labs, k_list=[20])
                last_r_at_20 = rk["R@20"]
            train_preds, train_labels = [], []

        if global_step % 100 == 0:
            wandb.log({
                "train/loss": loss.item() * GRAD_ACC,
                "train/lr": scheduler.get_last_lr()[0],
                "train/train_f1": last_train_f1,
                "train/R@20": last_r_at_20,
                "epoch": epoch + step / len(train_loader),
            }, step=global_step)

        if global_step % QUICK_EVAL_EVERY == 0:
            tqdm.write(f"\n>>> Quick validation at step {global_step}...")
            q_metrics = quick_evaluate(quick_val_loader, DEVICE)
            last_quick_f1 = q_metrics["micro_f1"]
            tqdm.write(
                f">>> Quick Val  | Micro F1: {q_metrics['micro_f1']:.4f} | "
                f"Macro F1: {q_metrics['macro_f1']:.4f} | "
                f"Precision: {q_metrics['precision']:.4f} | "
                f"Recall: {q_metrics['recall']:.4f} | "
                f"R@5: {q_metrics['R@5']:.3f} | "
                f"R@10: {q_metrics['R@10']:.3f} | "
                f"R@20: {q_metrics['R@20']:.3f} | "
                f"R@50: {q_metrics['R@50']:.3f}"
            )

            wandb.log({
                "quick_val/micro_f1": q_metrics["micro_f1"],
                "quick_val/macro_f1": q_metrics["macro_f1"],
                "quick_val/precision": q_metrics["precision"],
                "quick_val/recall": q_metrics["recall"],
                "quick_val/R@5": q_metrics["R@5"],
                "quick_val/R@10": q_metrics["R@10"],
                "quick_val/R@20": q_metrics["R@20"],
                "quick_val/R@50": q_metrics["R@50"],
            }, step=global_step)

        pbar.set_postfix({
            "loss": f"{loss.item()*GRAD_ACC:.4f}",
            "train_f1": f"{last_train_f1:.3f}",
            "val_f1": f"{last_quick_f1:.3f}",
            "R@20": f"{last_r_at_20:.3f}",
            "lr": f"{scheduler.get_last_lr()[0]:.2e}"
        })

    pbar.close()
    torch.cuda.empty_cache()

    print(f"\n── Epoch {epoch+1} Summary ──")
    print(f"  Train Loss: {total_loss/len(train_loader):.4f}")
    val_f1, val_loss = evaluate(val_loader, "Val")

    wandb.log({
        "epoch": epoch + 1,
        "epoch/train_loss": total_loss / len(train_loader),
        "epoch/val_loss": val_loss,
        "epoch/val_micro_f1": val_f1,
    }, step=global_step)

    checkpoint = {
        "epoch": epoch,
        "global_step": global_step,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "best_f1": best_f1,
        "val_f1": val_f1,
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    print(f"  💾 Checkpoint saved: {CHECKPOINT_PATH}")
    wandb.save(CHECKPOINT_PATH)

    if val_f1 > best_f1:
        best_f1 = val_f1
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print(f"  ✅ Best model saved — Micro F1: {best_f1:.4f}")
        wandb.save(BEST_MODEL_PATH)

# ── Final Test ────────────────────────────────────────────────────────
print("\n" + "="*60)
print("FINAL TEST RESULTS")
print("="*60)

if os.path.exists(BEST_MODEL_PATH):
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
    print("Loaded best model for test evaluation.")
else:
    print("Warning: No best model found. Using last epoch.")

test_f1, test_loss = evaluate(test_loader, "Test")

wandb.log({
    "test/micro_f1": test_f1,
    "test/loss": test_loss,
    "test/best_val_f1": best_f1,
})

# ── Inference Demo ────────────────────────────────────────────────────
print("\nSingle Note Inference:")
note = """
Patient is a 65 year old male with history of hypertension and type 2 diabetes
presenting with chest pain and shortness of breath. ECG shows ST elevation.
Treated for STEMI. Chronic kidney disease stage 3.
"""

enc  = tokenizer(note, max_length=MAX_LEN, truncation=True,
                 padding="max_length", return_tensors="pt")
ids  = enc["input_ids"].to(DEVICE)
mask = enc["attention_mask"].to(DEVICE)

model.eval()
with torch.no_grad():
    with torch.amp.autocast('cuda'):
        logits = model(ids, mask)
    probs = torch.sigmoid(logits).squeeze().cpu().numpy()

top_idx = np.argsort(probs)[::-1][:15]
predictions_table = []
print("\nTop predicted ICD codes:")
for i in top_idx:
    if probs[i] > 0.2:
        print(f"  {top_codes[i]:12s} — confidence: {probs[i]:.3f}")
        predictions_table.append([top_codes[i], float(probs[i])])

wandb.log({"inference/top_predictions": wandb.Table(
    columns=["ICD_Code", "Confidence"],
    data=predictions_table
)})

wandb.finish()
print("\n✅ Training complete. Check wandb dashboard for full logs.")
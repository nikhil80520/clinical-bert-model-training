import torch
import torch.nn as nn
import pickle
import requests
import numpy as np
from transformers import AutoTokenizer, AutoModel

# Download files from HF
base_url = "https://huggingface.co/nikhil061307/clinical-modernbert-icd-200/resolve/main"

print("Downloading model files...")

r = requests.get(f"{base_url}/pytorch_model.bin")
with open("pytorch_model.bin", "wb") as f:
    f.write(r.content)
print("✓ Weights downloaded")

r = requests.get(f"{base_url}/top_codes.pkl")
with open("top_codes.pkl", "wb") as f:
    f.write(r.content)
print("✓ Top codes downloaded")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("Simonlee711/Clinical_ModernBERT")

# 🔥 FIXED: Direct model class without ICDConfig
class ICDBioClinicalModernBERT(nn.Module):
    def __init__(self, num_labels=200):
        super().__init__()
        self.encoder = AutoModel.from_pretrained("Simonlee711/Clinical_ModernBERT")
        self.dropout = nn.Dropout(0.1)
        hidden = self.encoder.config.hidden_size
        self.label_attn = nn.Linear(hidden, num_labels)
        self.classifier = nn.Linear(hidden, num_labels)
    
    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_repr = out.last_hidden_state
        attn_weights = torch.softmax(self.label_attn(token_repr), dim=1)
        label_repr = torch.bmm(attn_weights.transpose(1, 2), token_repr)
        label_repr = self.dropout(label_repr)
        logits = (self.classifier.weight * label_repr).sum(-1) + self.classifier.bias
        return logits

# Create model with explicit 200 labels
model = ICDBioClinicalModernBERT(num_labels=200).to(DEVICE)
print(f"Model label_attn shape: {model.label_attn.weight.shape}")

# Load weights
model.load_state_dict(torch.load("pytorch_model.bin", map_location=DEVICE))
model.eval()
print("✓ Model loaded")

# Load top codes
with open("top_codes.pkl", "rb") as f:
    top_codes = pickle.load(f)
print(f"✓ Top codes loaded: {len(top_codes)} codes")

# Test inference
def predict(text, top_k=15, threshold=0.2):
    enc = tokenizer(
        text,
        max_length=4096,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )
    ids = enc["input_ids"].to(DEVICE)
    mask = enc["attention_mask"].to(DEVICE)
    
    with torch.no_grad():
        logits = model(ids, mask)
        probs = torch.sigmoid(logits).squeeze().cpu().numpy()
    
    top_indices = np.argsort(probs)[::-1][:top_k]
    
    predictions = []
    for idx in top_indices:
        if probs[idx] >= threshold:
            predictions.append({
                "icd_code": top_codes[idx],
                "confidence": float(probs[idx])
            })
    
    return predictions

# Test cases
test_notes = [
    "65-year-old male with hypertension, type 2 diabetes, hyperlipidemia, CKD stage 3. Presented with chest pain, SOB. ECG: ST elevation. Cardiac cath: 95% LAD occlusion. Stent placed.",
    
    "Patient with fever, cough, shortness of breath. Chest X-ray shows bilateral pneumonia. Started on antibiotics.",
    
    "45-year-old female with depression, anxiety, insomnia. On sertraline and lorazepam. Reports increased stress at work."
]

print("\n" + "="*60)
print("TESTING MODEL FROM HUGGINGFACE")
print("="*60)

for i, note in enumerate(test_notes, 1):
    print(f"\n--- Test Case {i} ---")
    print(f"Note: {note[:80]}...")
    
    results = predict(note, top_k=10)
    
    print("Top predictions:")
    for r in results[:5]:
        print(f"  {r['icd_code']:12s} — {r['confidence']:.3f}")

print("\n✅ Model test complete!")
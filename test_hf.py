import torch
import pickle
import requests
from transformers import AutoTokenizer

# Download files from HF
base_url = "https://huggingface.co/nikhil061307/clinical-modernbert-icd-200/resolve/main"

print("Downloading model files...")

# Download weights
r = requests.get(f"{base_url}/pytorch_model.bin")
with open("pytorch_model.bin", "wb") as f:
    f.write(r.content)
print("✓ Weights downloaded")

# Download top_codes
r = requests.get(f"{base_url}/top_codes.pkl")
with open("top_codes.pkl", "wb") as f:
    f.write(r.content)
print("✓ Top codes downloaded")

# Download model.py
r = requests.get(f"{base_url}/model.py")
with open("model.py", "wb") as f:
    f.write(r.content)
print("✓ Model class downloaded")

# Import model class
from model import ICDBioClinicalModernBERT, ICDConfig

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("Simonlee711/Clinical_ModernBERT")

# Load model
config = ICDConfig()
model = ICDBioClinicalModernBERT(config).to(DEVICE)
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
        outputs = model(input_ids=ids, attention_mask=mask)
        probs = torch.sigmoid(outputs["logits"]).squeeze().cpu().numpy()
    
    import numpy as np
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
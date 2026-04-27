import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
import json

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_NAME = "Simonlee711/Clinical_ModernBERT"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Model class
class ICDBioClinicalModernBERT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL_NAME)
        self.dropout = torch.nn.Dropout(0.1)
        hidden = self.encoder.config.hidden_size
        self.label_attn = torch.nn.Linear(hidden, 200)
        self.classifier = torch.nn.Linear(hidden, 200)
    
    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_repr = out.last_hidden_state
        attn_weights = torch.softmax(self.label_attn(token_repr), dim=1)
        label_repr = torch.bmm(attn_weights.transpose(1, 2), token_repr)
        label_repr = self.dropout(label_repr)
        logits = (self.classifier.weight * label_repr).sum(-1) + self.classifier.bias
        return logits

# Load model
model = ICDBioClinicalModernBERT().to(DEVICE)
model.load_state_dict(torch.load("best_bioclinical_modernbert.pt", map_location=DEVICE))
model.eval()

# 🔥 Load top_codes from checkpoint (not hardcoded)
checkpoint = torch.load("latest_checkpoint.pt", map_location=DEVICE)
# top_codes training mein save nahi hue, isliye training script se copy karo
# Ya training log se nikalo

# Better: training script mein top_codes save karo
import pickle
with open("top_codes.pkl", "rb") as f:
    top_codes = pickle.load(f)

# Demo note
demo_note = """
65-year-old male with hypertension, type 2 diabetes, hyperlipidemia,
CKD stage 3. Presented with chest pain, SOB. ECG: ST elevation.
Cardiac cath: 95% LAD occlusion. Stent placed. Discharged on
aspirin, clopidogrel, atorvastatin, metformin, insulin, lisinopril.
"""

enc = tokenizer(demo_note, max_length=4096, truncation=True, padding="max_length", return_tensors="pt")
ids = enc["input_ids"].to(DEVICE)
mask = enc["attention_mask"].to(DEVICE)

with torch.no_grad():
    with torch.amp.autocast('cuda'):
        logits = model(ids, mask)
    probs = torch.sigmoid(logits).squeeze().cpu().numpy()

print("\nTOP 15 PREDICTIONS:")
for i in np.argsort(probs)[::-1][:15]:
    print(f"  {top_codes[i]:12s} — {probs[i]:.3f}")
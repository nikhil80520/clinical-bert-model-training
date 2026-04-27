import torch
import torch.nn as nn
import numpy as np
from transformers import PreTrainedModel, PretrainedConfig, AutoTokenizer, AutoModel
from huggingface_hub import HfApi

# Config class
class ICDConfig(PretrainedConfig):
    model_type = "clinical-modernbert-icd"
    
    def __init__(self, num_labels=200, base_model="Simonlee711/Clinical_ModernBERT", **kwargs):
        self.num_labels = num_labels
        self.base_model = base_model
        super().__init__(**kwargs)

# Model class
class ICDBioClinicalModernBERT(PreTrainedModel):
    config_class = ICDConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.encoder = AutoModel.from_pretrained(config.base_model)
        self.dropout = nn.Dropout(0.1)
        hidden = self.encoder.config.hidden_size
        self.label_attn = nn.Linear(hidden, config.num_labels)
        self.classifier = nn.Linear(hidden, config.num_labels)
    
    def forward(self, input_ids, attention_mask, labels=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_repr = out.last_hidden_state
        attn_weights = torch.softmax(self.label_attn(token_repr), dim=1)
        label_repr = torch.bmm(attn_weights.transpose(1, 2), token_repr)
        label_repr = self.dropout(label_repr)
        logits = (self.classifier.weight * label_repr).sum(-1) + self.classifier.bias
        
        loss = None
        if labels is not None:
            loss_fct = nn.BCEWithLogitsLoss()
            loss = loss_fct(logits, labels)
        
        return {"loss": loss, "logits": logits} if loss is not None else {"logits": logits}

# Upload
repo_id = "nikhil061307/clinical-modernbert-icd-200"
api = HfApi()

# Save config
config = ICDConfig()
config_dict = {
    "model_type": "clinical-modernbert-icd",
    "num_labels": 200,
    "base_model": "Simonlee711/Clinical_ModernBERT"
}

import json
with open("config.json", "w") as f:
    json.dump(config_dict, f)

api.upload_file(
    path_or_fileobj="config.json",
    path_in_repo="config.json",
    repo_id=repo_id,
)

# Save model.py
with open("model.py", "w") as f:
    f.write('''import torch
import torch.nn as nn
from transformers import PreTrainedModel, PretrainedConfig, AutoModel

class ICDConfig(PretrainedConfig):
    model_type = "clinical-modernbert-icd"
    def __init__(self, num_labels=200, base_model="Simonlee711/Clinical_ModernBERT", **kwargs):
        self.num_labels = num_labels
        self.base_model = base_model
        super().__init__(**kwargs)

class ICDBioClinicalModernBERT(PreTrainedModel):
    config_class = ICDConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.encoder = AutoModel.from_pretrained(config.base_model)
        self.dropout = nn.Dropout(0.1)
        hidden = self.encoder.config.hidden_size
        self.label_attn = nn.Linear(hidden, config.num_labels)
        self.classifier = nn.Linear(hidden, config.num_labels)
    
    def forward(self, input_ids, attention_mask, labels=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_repr = out.last_hidden_state
        attn_weights = torch.softmax(self.label_attn(token_repr), dim=1)
        label_repr = torch.bmm(attn_weights.transpose(1, 2), token_repr)
        label_repr = self.dropout(label_repr)
        logits = (self.classifier.weight * label_repr).sum(-1) + self.classifier.bias
        
        loss = None
        if labels is not None:
            loss_fct = nn.BCEWithLogitsLoss()
            loss = loss_fct(logits, labels)
        
        return {"loss": loss, "logits": logits} if loss is not None else {"logits": logits}
''')

api.upload_file(
    path_or_fileobj="model.py",
    path_in_repo="model.py",
    repo_id=repo_id,
)

print(f"✅ Updated: https://huggingface.co/{repo_id}")
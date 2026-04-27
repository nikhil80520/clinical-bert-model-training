from huggingface_hub import HfApi, create_repo
import json

repo_id = "nikhil061307/clinical-modernbert-icd-200"
api = HfApi()

# Create repo
create_repo(repo_id, exist_ok=True)

# Upload model weights
api.upload_file(
    path_or_fileobj="best_bioclinical_modernbert.pt",
    path_in_repo="pytorch_model.bin",
    repo_id=repo_id,
)

# Upload top codes
api.upload_file(
    path_or_fileobj="top_codes.pkl",
    path_in_repo="top_codes.pkl",
    repo_id=repo_id,
)

# Upload model class
api.upload_file(
    path_or_fileobj="model.py",
    path_in_repo="model.py",
    repo_id=repo_id,
)

# Config
config = {
    "base_model": "Simonlee711/Clinical_ModernBERT",
    "num_labels": 200,
    "max_length": 4096,
    "test_micro_f1": 0.4374,
    "test_macro_f1": 0.4120,
}

with open("config.json", "w") as f:
    json.dump(config, f)

api.upload_file(
    path_or_fileobj="config.json",
    path_in_repo="config.json",
    repo_id=repo_id,
)

print(f"✅ Uploaded to: https://huggingface.co/{repo_id}")
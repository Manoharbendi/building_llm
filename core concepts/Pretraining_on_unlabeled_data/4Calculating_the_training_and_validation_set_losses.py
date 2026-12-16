import importlib.util
import os
import urllib.request
from pathlib import Path

import torch
import tiktoken

# Load 1previous_chapters.py via importlib because the filename starts with a digit
_spec = importlib.util.spec_from_file_location(
    "previous_chapters",
    Path(__file__).with_name("1previous_chapters.py"),
)
if _spec is None or _spec.loader is None:
    raise ImportError("Could not load 1previous_chapters.py")
_previous_chapters = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_previous_chapters)

GPTModel = _previous_chapters.GPTModel
generate_text_simple = _previous_chapters.generate_text_simple
create_dataloader_v1 = _previous_chapters.create_dataloader_v1


# =========================================================
# Setup
# =========================================================
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 256,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,
}

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.eval()

tokenizer = tiktoken.get_encoding("gpt2")


# =========================================================
# 1. Download "The Verdict" text (if not already cached)
# =========================================================
_shared_verdict = Path(__file__).resolve().parent.parent / "the-verdict.txt"
file_path = str(_shared_verdict) if _shared_verdict.exists() else "the-verdict.txt"
url = ("https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/"
       "main/ch02/01_main-chapter-code/the-verdict.txt")

if not os.path.exists(file_path):
    with urllib.request.urlopen(url) as response:
        text_data = response.read().decode("utf-8")
    with open(file_path, "w", encoding="utf-8") as file:
        file.write(text_data)
else:
    with open(file_path, "r", encoding="utf-8") as file:
        text_data = file.read()

total_characters = len(text_data)
total_tokens = len(tokenizer.encode(text_data))

print("Characters:", total_characters)   # 20479
print("Tokens:", total_tokens)            # 5145
print()


# =========================================================
# 2. Train / validation split
# =========================================================
train_ratio = 0.90
split_idx = int(train_ratio * len(text_data))

train_data = text_data[:split_idx]
val_data   = text_data[split_idx:]

print(f"Train chars: {len(train_data):,}  Val chars: {len(val_data):,}")
print()


# =========================================================
# 3. Build DataLoaders
# =========================================================
torch.manual_seed(123)

train_loader = create_dataloader_v1(
    train_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0,
)

val_loader = create_dataloader_v1(
    val_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=False,
    shuffle=False,
    num_workers=0,
)

print("Val loader:")
for x, y in val_loader:
    print(x.shape, y.shape)
print()


# =========================================================
# 4. Count tokens per split
# =========================================================
train_tokens = 0
for input_batch, target_batch in train_loader:
    train_tokens += input_batch.numel()

val_tokens = 0
for input_batch, target_batch in val_loader:
    val_tokens += input_batch.numel()

print("Training tokens:  ", train_tokens)
print("Validation tokens:", val_tokens)
print("All tokens:       ", train_tokens + val_tokens)
print()


# =========================================================
# 5. Loss helpers
# =========================================================
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch  = input_batch.to(device)
    target_batch = target_batch.to(device)

    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), target_batch.flatten()
    )
    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches


# =========================================================
# 6. Device + compute initial losses
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print("device:", device)
print()

torch.manual_seed(123)   # reproducible shuffling in the DataLoader

with torch.no_grad():    # no gradient tracking needed yet
    train_loss = calc_loss_loader(train_loader, model, device)
    val_loss   = calc_loss_loader(val_loader,   model, device)

print("Training loss:  ", train_loss)
print("Validation loss:", val_loss)
print()

# Perplexity
print("Training perplexity:  ", torch.exp(torch.tensor(train_loss)).item())
print("Validation perplexity:", torch.exp(torch.tensor(val_loss)).item())
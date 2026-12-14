import importlib.util
from pathlib import Path

import torch
import tiktoken

# Load 1previous_chapters.py via importlib because Python module names cannot start with a digit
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


# =========================================================
# GPT config
# =========================================================
GPT_CONFIG_124M = {
    "vocab_size": 50257,       # Vocabulary size
    "context_length": 256,     # Context length (book uses 256 in Ch.5)
    "emb_dim": 768,            # Embedding dimension
    "n_heads": 12,             # Number of attention heads
    "n_layers": 12,            # Number of layers
    "drop_rate": 0.1,          # Dropout rate
    "qkv_bias": False,         # Query-Key-Value bias
}


# =========================================================
# Build model
# =========================================================
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.eval()
print("Model built successfully")
print()


# =========================================================
# Text <-> token-ID helpers
# =========================================================
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)   # (1, n_tokens)
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)                            # remove batch dim
    return tokenizer.decode(flat.tolist())


# =========================================================
# Run the demo
# =========================================================
torch.manual_seed(123)
tokenizer = tiktoken.get_encoding("gpt2")

start_context = "Every effort moves you"

# ---- 1. Text -> token IDs ----
token_ids = text_to_token_ids(start_context, tokenizer)
print("text_to_token_ids:", token_ids)
print()

# ---- 2. Token IDs -> text (round-trip) ----
decoded = token_ids_to_text(token_ids, tokenizer)
print("token_ids_to_text:", decoded)
print()

# ---- 3. Generate ----
token_ids = generate_text_simple(
    model=model,
    idx=text_to_token_ids(start_context, tokenizer),
    max_new_tokens=10,
    context_size=GPT_CONFIG_124M["context_length"],
)

print("Generated token IDs:", token_ids.squeeze(0).tolist())
print("Generated shape:", token_ids.squeeze(0).shape)
print("Generated text:", token_ids_to_text(token_ids, tokenizer))
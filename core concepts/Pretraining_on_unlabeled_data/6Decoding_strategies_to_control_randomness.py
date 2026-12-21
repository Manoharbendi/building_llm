import importlib.util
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


# =========================================================
# Config & helpers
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


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(encoded).unsqueeze(0)


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())


# =========================================================
# Initialize model (or load saved weights if available)
# =========================================================
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)

_weights_path = Path(__file__).with_name("model.pth")
if _weights_path.exists():
    model.load_state_dict(torch.load(_weights_path, map_location="cpu", weights_only=True))

# ---- Move model to CPU and switch to eval mode ----
model.to("cpu")
model.eval()

# ---- Load tokenizer ----
tokenizer = tiktoken.get_encoding("gpt2")

# ---- Generate ----
token_ids = generate_text_simple(
    model=model,
    idx=text_to_token_ids("Every effort moves you", tokenizer),
    max_new_tokens=25,
    context_size=GPT_CONFIG_124M["context_length"],
)

print("Output text:\n", token_ids_to_text(token_ids, tokenizer))
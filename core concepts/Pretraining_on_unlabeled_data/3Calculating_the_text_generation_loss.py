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
# Helpers
# =========================================================
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(encoded).unsqueeze(0)


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())


# =========================================================
# 1. Input / target tensors
# =========================================================
inputs = torch.tensor([
    [16833, 3626, 6100],     # "every effort moves"
    [40,    1107, 588],      # "I really like"
])

targets = torch.tensor([
    [3626, 6100, 345],       # " effort moves you"
    [1107, 588,  11311],     # " really like chocolate"
])


# =========================================================
# 2. Forward pass
# =========================================================
with torch.no_grad():
    logits = model(inputs)

print("logits.shape:", logits.shape)       # (2, 3, 50257)

probas = torch.softmax(logits, dim=-1)
print("probas.shape:", probas.shape)       # (2, 3, 50257)


# =========================================================
# 3. Greedy predictions
# =========================================================
token_ids = torch.argmax(probas, dim=-1, keepdim=True)
print("Token IDs:\n", token_ids)

print(f"Targets batch 1:  {token_ids_to_text(targets[0], tokenizer)}")
print(f"Outputs batch 1:  {token_ids_to_text(token_ids[0].flatten(), tokenizer)}")


# =========================================================
# 4. Per-token probabilities of the correct targets
# =========================================================
text_idx = 0
target_probas_1 = probas[text_idx, [0, 1, 2], targets[text_idx]]
print("\nText 1:", target_probas_1)

text_idx = 1
target_probas_2 = probas[text_idx, [0, 1, 2], targets[text_idx]]
print("Text 2:", target_probas_2)


# =========================================================
# 5. Log-probabilities + mean negative log-likelihood
# =========================================================
log_probas = torch.log(torch.cat((target_probas_1, target_probas_2)))
print("\nlog_probas:", log_probas)

avg_log_probas = torch.mean(log_probas)
print("avg_log_probas:", avg_log_probas)

neg_avg_log_probas = avg_log_probas * -1
print("neg_avg_log_probas (≈ loss):", neg_avg_log_probas)


# =========================================================
# 6. Cross-entropy the proper way (flatten logits & targets)
# =========================================================
logits_flat  = logits.flatten(0, 1)        # (6, 50257)
targets_flat = targets.flatten()           # (6,)

print("\nlogits_flat.shape:", logits_flat.shape)
print("targets_flat.shape:", targets_flat.shape)

loss = torch.nn.functional.cross_entropy(logits_flat, targets_flat)
print("\ncross_entropy loss:", loss.item())


# =========================================================
# 7. Perplexity
# =========================================================
perplexity = torch.exp(loss)
print("perplexity:", perplexity.item())
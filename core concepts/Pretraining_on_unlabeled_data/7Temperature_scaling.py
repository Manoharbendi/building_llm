import torch
import matplotlib.pyplot as plt


# =========================================================
# 1. Tiny toy vocabulary
# =========================================================
vocab = {
    "closer":  0,
    "every":   1,
    "effort":  2,
    "forward": 3,
    "inches":  4,
    "moves":   5,
    "pizza":   6,
    "toward":  7,
    "you":     8,
}

inverse_vocab = {v: k for k, v in vocab.items()}
print("inverse_vocab:", inverse_vocab)
print()


# =========================================================
# 2. Fake next-token logits (would come from model(x))
# =========================================================
next_token_logits = torch.tensor(
    [4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79]
)

probas = torch.softmax(next_token_logits, dim=0)
print("probas:", probas)
print()

# ---- Greedy pick ----
next_token_id = torch.argmax(probas).item()
print("Greedy next_token_id:", next_token_id)
print("Greedy next token:   ", inverse_vocab[next_token_id])
print()

# ---- Sampling pick ----
torch.manual_seed(123)
next_token_id = torch.multinomial(probas, num_samples=1).item()
print("Sampled next_token_id:", next_token_id)
print("Sampled next token:   ", inverse_vocab[next_token_id])
print()


# =========================================================
# 3. Monte-Carlo sampling frequency check
# =========================================================
def print_sampled_tokens(probas):
    torch.manual_seed(123)   # reproducible sampling
    sample = [torch.multinomial(probas, num_samples=1).item() for _ in range(1000)]
    sampled_ids = torch.bincount(torch.tensor(sample))

    for i, freq in enumerate(sampled_ids):
        print(f"{freq} x {inverse_vocab[i]}")


print("Sampled tokens (out of 1000):")
print_sampled_tokens(probas)
print()


# =========================================================
# 4. Temperature scaling
# =========================================================
def softmax_with_temperature(logits, temperature):
    scaled_logits = logits / temperature
    return torch.softmax(scaled_logits, dim=0)


# Apply different temperatures to compare distributions
temperatures = [1, 0.1, 5]
scaled_probas = [softmax_with_temperature(next_token_logits, T)
                 for T in temperatures]

for T, p in zip(temperatures, scaled_probas):
    print(f"\nTemperature = {T}:")
    print("  probs:", p)
    print("  argmax:", inverse_vocab[torch.argmax(p).item()])



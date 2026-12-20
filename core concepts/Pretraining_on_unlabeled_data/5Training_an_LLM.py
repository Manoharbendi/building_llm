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
# Helpers (from earlier sections)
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


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(encoded).unsqueeze(0)


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())


# =========================================================
# Evaluation + sample generation
# =========================================================
def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device,
                                      num_batches=eval_iter)
        val_loss   = calc_loss_loader(val_loader,   model, device,
                                      num_batches=eval_iter)
    model.train()
    return train_loss, val_loss



def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, idx=encoded,
            max_new_tokens=50, context_size=context_size,
        )
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))   # compact single-line print
    model.train()


# =========================================================
# Main training loop
# =========================================================
def train_model_simple(model, train_loader, val_loader, optimizer,
                       device, num_epochs, eval_freq, eval_iter,
                       start_context, tokenizer):
    # Initialize lists to track losses and tokens seen
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    # Main training loop
    for epoch in range(num_epochs):
        model.train()   # Set model to training mode

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()                       # reset gradients
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()                             # compute gradients
            optimizer.step()                            # update weights

            tokens_seen += input_batch.numel()
            global_step += 1

            # Optional evaluation step
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        # Print a sample text after each epoch
        generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen


# =========================================================
# Setup: device, model, optimizer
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.to(device)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=0.0004, weight_decay=0.1
)


# =========================================================
# Tokenizer, data & DataLoaders
# =========================================================
tokenizer = tiktoken.get_encoding("gpt2")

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

train_ratio = 0.90
split_idx = int(train_ratio * len(text_data))
train_data = text_data[:split_idx]
val_data = text_data[split_idx:]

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


# =========================================================
# Run training
# =========================================================
num_epochs = 10

train_losses, val_losses, tokens_seen = train_model_simple(
    model, train_loader, val_loader, optimizer, device,
    num_epochs=num_epochs,
    eval_freq=5,
    eval_iter=5,
    start_context="Every effort moves you",
    tokenizer=tokenizer,
)

import torch
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# =========================================================
# Plot training + validation losses
# =========================================================
def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    fig, ax1 = plt.subplots(figsize=(5, 3))

    # Plot training and validation loss against epochs
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))   # integer x-ticks
    ax1.legend(loc="upper right")

    # Create a second x-axis for tokens seen
    ax2 = ax1.twiny()                                        # shares y-axis
    ax2.plot(tokens_seen, train_losses, alpha=0)             # invisible plot for tick alignment
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()                                       # make room
    plt.savefig("loss-plot.pdf")
    plt.show()


# =========================================================
# Draw the plot from your training run
# =========================================================
# NOTE: the following variables already exist in your session
#       from the train_model_simple(...) call:
#         - num_epochs
#         - train_losses
#         - val_losses
#         - tokens_seen

epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)
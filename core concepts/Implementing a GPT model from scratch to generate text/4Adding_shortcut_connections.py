import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------
# GELU (from previous step)
# ---------------------------------------------------------
class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))


# ---------------------------------------------------------
# Deep neural network with optional shortcut connections
# ---------------------------------------------------------
class ExampleDeepNeuralNetwork(nn.Module):
    def __init__(self, layer_sizes, use_shortcut):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(layer_sizes[0], layer_sizes[1]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[1], layer_sizes[2]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[2], layer_sizes[3]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[3], layer_sizes[4]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[4], layer_sizes[5]), GELU()),
        ])

    def forward(self, x):
        for layer in self.layers:
            layer_output = layer(x)

            # Apply shortcut only if shapes match
            if self.use_shortcut and x.shape == layer_output.shape:
                x = x + layer_output
            else:
                x = layer_output
        return x


# ---------------------------------------------------------
# Gradient inspection helper
# ---------------------------------------------------------
def print_gradients(model, x):
    # Forward pass
    output = model(x)
    target = torch.tensor([[0.0]])

    # Loss
    loss = nn.MSELoss()
    loss = loss(output, target)

    # Backward pass
    loss.backward()

    for name, param in model.named_parameters():
        if 'weight' in name:
            print(f"{name} has gradient mean of "
                  f"{param.grad.abs().mean().item()}")


# ---------------------------------------------------------
# Compare gradients WITHOUT vs WITH shortcuts
# ---------------------------------------------------------
layer_sizes = [3, 3, 3, 3, 3, 1]

sample_input = torch.tensor([[1., 0., 1.]])

print("=" * 60)
print("WITHOUT shortcut connections")
print("=" * 60)
torch.manual_seed(123)
model_without_shortcut = ExampleDeepNeuralNetwork(
    layer_sizes, use_shortcut=False
)
print_gradients(model_without_shortcut, sample_input)

print()
print("=" * 60)
print("WITH shortcut connections")
print("=" * 60)
torch.manual_seed(123)
model_with_shortcut = ExampleDeepNeuralNetwork(
    layer_sizes, use_shortcut=True
)
print_gradients(model_with_shortcut, sample_input)
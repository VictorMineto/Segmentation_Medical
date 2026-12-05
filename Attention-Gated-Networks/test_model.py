
import torch
from models.networks import get_network

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

print("Using device:", device)

model = get_network(
    name="unet_grid_gating",
    n_classes=5,
    in_channels=1,
    tensor_dim="3D",
    feature_scale=4,
    nonlocal_mode="concatenation"
).to(device)

model.eval()

x = torch.randn(1, 1, 64, 64, 16).to(device)

with torch.no_grad():
    y = model(x)

print("Input shape:", x.shape)
print("Output shape:", y.shape)
print("Output device:", y.device)
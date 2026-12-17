
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import os
import urllib.request

# ---------------------------------
# 1. Set random seeds
# ---------------------------------

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---------------------------------
# 2. Load MNIST Dataset
# ---------------------------------

if not os.path.exists("mnist.npz"):
    print("Downloading MNIST dataset...")
    url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
    urllib.request.urlretrieve(url, "mnist.npz")

with np.load("mnist.npz") as data:
    X_train = data["x_train"][:5000]
    y_train = data["y_train"][:5000]
    X_test = data["x_test"][:1000]
    y_test = data["y_test"][:1000]

# Normalize and flatten images
X_train = X_train.reshape(-1, 784).astype("float32") / 255.0
X_test = X_test.reshape(-1, 784).astype("float32") / 255.0

# Convert NumPy arrays to PyTorch tensors
X_train = torch.tensor(X_train)
y_train = torch.tensor(y_train, dtype=torch.long)

X_test = torch.tensor(X_test)
y_test = torch.tensor(y_test, dtype=torch.long)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ---------------------------------
# 3. Create DataLoader
# ---------------------------------

train_dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True
)

# ---------------------------------
# 4. Build Neural Network
# ---------------------------------

class MNISTNetwork(nn.Module):

    def __init__(self):
        super(MNISTNetwork, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


model = MNISTNetwork().to(device)

print("\nNeural Network Architecture:")
print(model)

# ---------------------------------
# 5. Define Loss and Optimizer
# ---------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# ---------------------------------
# 6. Train the Neural Network
# ---------------------------------

epochs = 10

print("\nStarting Training...\n")

for epoch in range(epochs):

    model.train()
    total_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()

        # Update weights
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    # Evaluate model
    model.eval()

    with torch.no_grad():
        predictions = model(X_test.to(device))
        predicted_labels = torch.argmax(predictions, dim=1)

        accuracy = (
            (predicted_labels == y_test.to(device))
            .float()
            .mean()
            .item() * 100
        )

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {average_loss:.4f} | "
        f"Test Accuracy: {accuracy:.2f}%"
    )

# ---------------------------------
# 7. Save Model
# ---------------------------------

torch.save(model.state_dict(), "day13_pytorch_model.pth")

print("\nTraining completed successfully!")
print("Model saved as day13_pytorch_model.pth")

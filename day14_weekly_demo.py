import os
import csv
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. SETUP
# --------------------------------------------------

np.random.seed(42)
torch.manual_seed(42)

DATA_FILE = "mnist.npz"

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        "mnist.npz not found. Keep your existing MNIST dataset "
        "in the project folder."
    )

data = np.load(DATA_FILE)

X_train = data["x_train"][:5000].reshape(-1, 784).astype(np.float32) / 255.0
y_train = data["y_train"][:5000].astype(np.int64)

X_test = data["x_test"][:1000].reshape(-1, 784).astype(np.float32) / 255.0
y_test = data["y_test"][:1000].astype(np.int64)

INPUT_SIZE = 784
HIDDEN_SIZE = 64
OUTPUT_SIZE = 10
EPOCHS = 5
BATCH_SIZE = 128
LEARNING_RATE = 0.01

experiment_log = []

print("=" * 55)
print("DAY 14 - WEEKLY NEURAL NETWORK DEMO")
print("=" * 55)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# --------------------------------------------------
# 2. NUMPY NEURAL NETWORK FROM SCRATCH
# --------------------------------------------------

print("\nNUMPY NEURAL NETWORK TRAINING")

W1 = np.random.randn(INPUT_SIZE, HIDDEN_SIZE) * np.sqrt(2 / INPUT_SIZE)
b1 = np.zeros((1, HIDDEN_SIZE))

W2 = np.random.randn(HIDDEN_SIZE, OUTPUT_SIZE) * np.sqrt(2 / HIDDEN_SIZE)
b2 = np.zeros((1, OUTPUT_SIZE))


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def numpy_predict(X):
    hidden = np.maximum(0, X @ W1 + b1)
    output = softmax(hidden @ W2 + b2)
    return output


def numpy_accuracy(X, y):
    predictions = np.argmax(numpy_predict(X), axis=1)
    return np.mean(predictions == y)


numpy_losses = []

for epoch in range(EPOCHS):
    indices = np.random.permutation(len(X_train))
    total_loss = 0

    for start in range(0, len(X_train), BATCH_SIZE):
        batch_indices = indices[start:start + BATCH_SIZE]

        X_batch = X_train[batch_indices]
        y_batch = y_train[batch_indices]

        # Forward propagation
        z1 = X_batch @ W1 + b1
        a1 = np.maximum(0, z1)

        z2 = a1 @ W2 + b2
        probabilities = softmax(z2)

        # Cross-entropy loss
        batch_size = len(X_batch)
        loss = -np.mean(
            np.log(probabilities[np.arange(batch_size), y_batch] + 1e-9)
        )
        total_loss += loss * batch_size

        # Backpropagation
        dz2 = probabilities.copy()
        dz2[np.arange(batch_size), y_batch] -= 1
        dz2 /= batch_size

        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ W2.T
        dz1 = da1 * (z1 > 0)

        dW1 = X_batch.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Update weights
        W2 -= LEARNING_RATE * dW2
        b2 -= LEARNING_RATE * db2
        W1 -= LEARNING_RATE * dW1
        b1 -= LEARNING_RATE * db1

    average_loss = total_loss / len(X_train)
    train_acc = numpy_accuracy(X_train, y_train)
    test_acc = numpy_accuracy(X_test, y_test)

    numpy_losses.append(average_loss)

    experiment_log.append([
        "NumPy", epoch + 1, average_loss,
        train_acc, test_acc, LEARNING_RATE, BATCH_SIZE
    ])

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {average_loss:.4f} | "
        f"Train Accuracy: {train_acc * 100:.2f}% | "
        f"Test Accuracy: {test_acc * 100:.2f}%"
    )


# --------------------------------------------------
# 3. PYTORCH NEURAL NETWORK
# --------------------------------------------------

print("\nPYTORCH NEURAL NETWORK TRAINING")

device = torch.device("cpu")

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)

X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

train_dataset = torch.utils.data.TensorDataset(
    X_train_tensor, y_train_tensor
)

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)


class MNISTClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE)
        )

    def forward(self, x):
        return self.network(x)


model = MNISTClassifier().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.SGD(
    model.parameters(),
    lr=LEARNING_RATE
)

pytorch_losses = []

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(images)

    average_loss = total_loss / len(train_dataset)

    model.eval()

    with torch.no_grad():
        train_predictions = model(X_train_tensor).argmax(dim=1)
        test_predictions = model(X_test_tensor).argmax(dim=1)

        train_acc = (
            (train_predictions == y_train_tensor).float().mean().item()
        )

        test_acc = (
            (test_predictions == y_test_tensor).float().mean().item()
        )

    pytorch_losses.append(average_loss)

    experiment_log.append([
        "PyTorch", epoch + 1, average_loss,
        train_acc, test_acc, LEARNING_RATE, BATCH_SIZE
    ])

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {average_loss:.4f} | "
        f"Train Accuracy: {train_acc * 100:.2f}% | "
        f"Test Accuracy: {test_acc * 100:.2f}%"
    )


# --------------------------------------------------
# 4. SAVE EXPERIMENT LOG
# --------------------------------------------------

with open("day14_experiment_log.csv", "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Model", "Epoch", "Training Loss",
        "Training Accuracy", "Test Accuracy",
        "Learning Rate", "Batch Size"
    ])

    writer.writerows(experiment_log)


# --------------------------------------------------
# 5. SAVE PYTORCH MODEL
# --------------------------------------------------

torch.save(model.state_dict(), "day14_pytorch_model.pth")


# --------------------------------------------------
# 6. COMPARE BOTH MODELS
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.plot(range(1, EPOCHS + 1), numpy_losses, marker="o",
         label="NumPy")

plt.plot(range(1, EPOCHS + 1), pytorch_losses, marker="s",
         label="PyTorch")

plt.title("Day 14 - Training Loss Comparison")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("day14_loss_comparison.png")
plt.show()


# --------------------------------------------------
# 7. FINAL RESULTS
# --------------------------------------------------

numpy_final_accuracy = numpy_accuracy(X_test, y_test)

model.eval()
with torch.no_grad():
    pytorch_final_accuracy = (
        (model(X_test_tensor).argmax(dim=1) == y_test_tensor)
        .float().mean().item()
    )

print("\n" + "=" * 55)
print("FINAL MODEL COMPARISON")
print("=" * 55)

print(f"NumPy Test Accuracy:   {numpy_final_accuracy * 100:.2f}%")
print(f"PyTorch Test Accuracy: {pytorch_final_accuracy * 100:.2f}%")

print("\nFiles created successfully:")
print("1. day14_experiment_log.csv")
print("2. day14_loss_comparison.png")
print("3. day14_pytorch_model.pth")

print("\nDAY 14 WEEKLY DEMO COMPLETED!")
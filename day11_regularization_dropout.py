
import os
import urllib.request
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# 1. Load MNIST dataset
print("Loading MNIST dataset...")

dataset_url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"

if not os.path.exists("mnist.npz"):
    print("Downloading MNIST dataset...")
    urllib.request.urlretrieve(dataset_url, "mnist.npz")

with np.load("mnist.npz") as data:
    X_full = data["x_train"]
    y_full = data["y_train"]

# 2. Prepare training and validation subsets
X_pool, _, y_pool, _ = train_test_split(
    X_full,
    y_full,
    train_size=6000,
    random_state=42,
    stratify=y_full
)

X_train, X_val, y_train, y_val = train_test_split(
    X_pool,
    y_pool,
    train_size=5000,
    random_state=42,
    stratify=y_pool
)

# Flatten images and normalize pixels
X_train = X_train.reshape(-1, 784).astype(np.float32) / 255.0
X_val = X_val.reshape(-1, 784).astype(np.float32) / 255.0

# One-hot encoding
def one_hot(labels):
    result = np.zeros((len(labels), 10))
    result[np.arange(len(labels)), labels] = 1
    return result

Y_train = one_hot(y_train)
Y_val = one_hot(y_val)

# 3. Neural network settings
input_size = 784
hidden_size = 128
output_size = 10

learning_rate = 0.01
epochs = 15
batch_size = 128

# 4. Activation functions
def relu(Z):
    return np.maximum(0, Z)

def softmax(Z):
    Z = Z - np.max(Z, axis=1, keepdims=True)
    exp_values = np.exp(Z)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)

def cross_entropy(Y, predictions):
    return -np.mean(
        np.sum(Y * np.log(predictions + 1e-9), axis=1)
    )

# 5. Evaluation without dropout
def evaluate(X, Y, W1, b1, W2, b2):
    Z1 = X @ W1 + b1
    A1 = relu(Z1)

    Z2 = A1 @ W2 + b2
    A2 = softmax(Z2)

    loss = cross_entropy(Y, A2)
    accuracy = np.mean(
        np.argmax(A2, axis=1) == np.argmax(Y, axis=1)
    ) * 100

    return loss, accuracy

# 6. Train a model
def train_model(name, l2_lambda=0.0, dropout_rate=0.0):

    print("\nTraining:", name)

    rng = np.random.default_rng(42)

    W1 = rng.standard_normal(
        (input_size, hidden_size)
    ) * np.sqrt(2 / input_size)

    b1 = np.zeros((1, hidden_size))

    W2 = rng.standard_normal(
        (hidden_size, output_size)
    ) * np.sqrt(2 / hidden_size)

    b2 = np.zeros((1, output_size))

    keep_probability = 1 - dropout_rate

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    for epoch in range(epochs):

        indices = rng.permutation(len(X_train))

        X_shuffled = X_train[indices]
        Y_shuffled = Y_train[indices]

        for start in range(0, len(X_shuffled), batch_size):

            X_batch = X_shuffled[start:start + batch_size]
            Y_batch = Y_shuffled[start:start + batch_size]

            m = len(X_batch)

            # Forward propagation
            Z1 = X_batch @ W1 + b1
            A1 = relu(Z1)

            # Dropout during training
            if dropout_rate > 0:
                dropout_mask = (
                    rng.random(A1.shape) < keep_probability
                ) / keep_probability

                A1 = A1 * dropout_mask
            else:
                dropout_mask = 1.0

            Z2 = A1 @ W2 + b2
            A2 = softmax(Z2)

            # Backpropagation
            dZ2 = (A2 - Y_batch) / m

            dW2 = A1.T @ dZ2
            db2 = np.sum(dZ2, axis=0, keepdims=True)

            dA1 = dZ2 @ W2.T
            dA1 = dA1 * dropout_mask

            dZ1 = dA1 * (Z1 > 0)

            dW1 = X_batch.T @ dZ1
            db1 = np.sum(dZ1, axis=0, keepdims=True)

            # L2 regularization
            dW2 += (l2_lambda / m) * W2
            dW1 += (l2_lambda / m) * W1

            # Update parameters
            W1 -= learning_rate * dW1
            b1 -= learning_rate * db1

            W2 -= learning_rate * dW2
            b2 -= learning_rate * db2

        # Evaluate without dropout
        train_loss, train_acc = evaluate(
            X_train, Y_train, W1, b1, W2, b2
        )

        val_loss, val_acc = evaluate(
            X_val, Y_val, W1, b1, W2, b2
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Acc: {val_acc:.2f}%"
        )

    return history


# 7. Train baseline model
baseline = train_model(
    "Baseline Model",
    l2_lambda=0.0,
    dropout_rate=0.0
)

# 8. Train regularized model
regularized = train_model(
    "L2 + Dropout Model",
    l2_lambda=0.001,
    dropout_rate=0.2
)

# 9. Compare learning curves
epochs_range = range(1, epochs + 1)

plt.figure(figsize=(10, 6))

plt.plot(
    epochs_range,
    baseline["train_loss"],
    label="Baseline Training Loss"
)

plt.plot(
    epochs_range,
    baseline["val_loss"],
    label="Baseline Validation Loss"
)

plt.plot(
    epochs_range,
    regularized["train_loss"],
    label="L2 + Dropout Training Loss"
)

plt.plot(
    epochs_range,
    regularized["val_loss"],
    label="L2 + Dropout Validation Loss"
)

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Learning Curves: Baseline vs L2 + Dropout")
plt.legend()
plt.grid(True)

plt.savefig("day11_learning_curves.png")
plt.show()

# 10. Final comparison
print("\nFINAL MODEL COMPARISON")

print(
    "Baseline Validation Accuracy:",
    f"{baseline['val_accuracy'][-1]:.2f}%"
)

print(
    "Regularized Validation Accuracy:",
    f"{regularized['val_accuracy'][-1]:.2f}%"
)

print("\nDay 11 completed successfully!")

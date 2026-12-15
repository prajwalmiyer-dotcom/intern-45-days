
import numpy as np
import matplotlib.pyplot as plt
import os
import urllib.request

# -------------------------------
# 1. Load MNIST Dataset
# -------------------------------

if not os.path.exists("mnist.npz"):
    print("Downloading MNIST dataset...")
    url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
    urllib.request.urlretrieve(url, "mnist.npz")

with np.load("mnist.npz") as data:
    X_train = data["x_train"][:5000]
    y_train = data["y_train"][:5000]
    X_test = data["x_test"][:1000]
    y_test = data["y_test"][:1000]

X_train = X_train.reshape(5000, 784).astype("float32") / 255.0
X_test = X_test.reshape(1000, 784).astype("float32") / 255.0

def one_hot(y):
    result = np.zeros((len(y), 10))
    result[np.arange(len(y)), y] = 1
    return result

Y_train = one_hot(y_train)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# -------------------------------
# 2. Neural Network Functions
# -------------------------------

def initialize_parameters():
    np.random.seed(42)

    W1 = np.random.randn(784, 128) * np.sqrt(2 / 784)
    b1 = np.zeros((1, 128))

    W2 = np.random.randn(128, 10) * np.sqrt(2 / 128)
    b2 = np.zeros((1, 10))

    return W1, b1, W2, b2


def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def forward(X, W1, b1, W2, b2):
    Z1 = X @ W1 + b1
    A1 = np.maximum(0, Z1)

    Z2 = A1 @ W2 + b2
    A2 = softmax(Z2)

    return A1, A2


def calculate_loss(X, Y, W1, b1, W2, b2):
    _, predictions = forward(X, W1, b1, W2, b2)
    loss = -np.mean(np.sum(Y * np.log(predictions + 1e-8), axis=1))
    return loss


def calculate_accuracy(X, y, W1, b1, W2, b2):
    _, predictions = forward(X, W1, b1, W2, b2)
    predicted_labels = np.argmax(predictions, axis=1)
    return np.mean(predicted_labels == y) * 100


# -------------------------------
# 3. Mini-Batch Training
# -------------------------------

def train_model(optimizer_name, epochs=10, batch_size=128):

    W1, b1, W2, b2 = initialize_parameters()

    learning_rate = {
        "SGD": 0.1,
        "Momentum": 0.01,
        "Adam": 0.001
    }[optimizer_name]

    # Momentum and Adam variables
    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8

    parameters = [W1, b1, W2, b2]

    velocity = [np.zeros_like(p) for p in parameters]
    first_moment = [np.zeros_like(p) for p in parameters]
    second_moment = [np.zeros_like(p) for p in parameters]

    losses = []
    step = 0

    rng = np.random.default_rng(123)

    print("\nTraining with", optimizer_name)

    for epoch in range(epochs):

        indices = rng.permutation(len(X_train))
        X_shuffled = X_train[indices]
        Y_shuffled = Y_train[indices]

        for start in range(0, len(X_train), batch_size):

            end = start + batch_size
            X_batch = X_shuffled[start:end]
            Y_batch = Y_shuffled[start:end]

            # Forward propagation
            A1, A2 = forward(X_batch, W1, b1, W2, b2)

            # Backpropagation
            m = len(X_batch)

            dZ2 = (A2 - Y_batch) / m
            dW2 = A1.T @ dZ2
            db2 = np.sum(dZ2, axis=0, keepdims=True)

            dA1 = dZ2 @ W2.T
            dZ1 = dA1 * (A1 > 0)

            dW1 = X_batch.T @ dZ1
            db1 = np.sum(dZ1, axis=0, keepdims=True)

            gradients = [dW1, db1, dW2, db2]
            parameters = [W1, b1, W2, b2]

            step += 1

            # -----------------------
            # Mini-Batch SGD
            # -----------------------
            if optimizer_name == "SGD":

                for i in range(4):
                    parameters[i] -= learning_rate * gradients[i]

            # -----------------------
            # SGD with Momentum
            # -----------------------
            elif optimizer_name == "Momentum":

                for i in range(4):
                    velocity[i] = (
                        beta1 * velocity[i]
                        + (1 - beta1) * gradients[i]
                    )

                    parameters[i] -= learning_rate * velocity[i]

            # -----------------------
            # Adam Optimizer
            # -----------------------
            elif optimizer_name == "Adam":

                for i in range(4):

                    first_moment[i] = (
                        beta1 * first_moment[i]
                        + (1 - beta1) * gradients[i]
                    )

                    second_moment[i] = (
                        beta2 * second_moment[i]
                        + (1 - beta2) * gradients[i] ** 2
                    )

                    m_hat = first_moment[i] / (1 - beta1 ** step)
                    v_hat = second_moment[i] / (1 - beta2 ** step)

                    parameters[i] -= (
                        learning_rate * m_hat
                        / (np.sqrt(v_hat) + epsilon)
                    )

            W1, b1, W2, b2 = parameters

        # Calculate loss after each epoch
        epoch_loss = calculate_loss(
            X_train, Y_train, W1, b1, W2, b2
        )

        losses.append(epoch_loss)

        accuracy = calculate_accuracy(
            X_test, y_test, W1, b1, W2, b2
        )

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {epoch_loss:.4f} | "
            f"Test Accuracy: {accuracy:.2f}%"
        )

    return losses, W1, b1, W2, b2


# -------------------------------
# 4. Train All Three Optimizers
# -------------------------------

sgd_losses, *_ = train_model("SGD")
momentum_losses, *_ = train_model("Momentum")
adam_losses, *_ = train_model("Adam")


# -------------------------------
# 5. Plot Loss Comparison
# -------------------------------

epochs = range(1, 11)

plt.figure(figsize=(10, 6))

plt.plot(epochs, sgd_losses, marker="o", label="Mini-Batch SGD")
plt.plot(epochs, momentum_losses, marker="s", label="SGD with Momentum")
plt.plot(epochs, adam_losses, marker="^", label="Adam")

plt.title("Loss Comparison of Optimization Algorithms")
plt.xlabel("Epochs")
plt.ylabel("Training Loss")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("day12_optimizer_comparison.png", dpi=300)

print("\nLoss comparison graph saved successfully!")

plt.show()

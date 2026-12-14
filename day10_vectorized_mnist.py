
import os
import urllib.request
import numpy as np
from sklearn.model_selection import train_test_split

np.random.seed(42)

# 1. Download MNIST dataset
print("Loading MNIST dataset...")

dataset_url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
dataset_file = "mnist.npz"

if not os.path.exists(dataset_file):
    print("Downloading MNIST dataset...")
    urllib.request.urlretrieve(dataset_url, dataset_file)

with np.load(dataset_file) as data:
    X_train_full = data["x_train"]
    y_train_full = data["y_train"]
    X_test_full = data["x_test"]
    y_test_full = data["y_test"]

# 2. Flatten images: 28 x 28 becomes 784
X_train_full = X_train_full.reshape(-1, 784).astype(np.float32)
X_test_full = X_test_full.reshape(-1, 784).astype(np.float32)

# 3. Select a smaller subset
X_train, _, y_train, _ = train_test_split(
    X_train_full,
    y_train_full,
    train_size=5000,
    random_state=42,
    stratify=y_train_full
)

X_test, _, y_test, _ = train_test_split(
    X_test_full,
    y_test_full,
    train_size=1000,
    random_state=42,
    stratify=y_test_full
)

# 4. Normalize pixel values
X_train /= 255.0
X_test /= 255.0

# 5. One-hot encoding
def one_hot(labels, classes=10):
    result = np.zeros((len(labels), classes))
    result[np.arange(len(labels)), labels] = 1
    return result

Y_train = one_hot(y_train)
Y_test = one_hot(y_test)

# 6. Neural network architecture
input_size = 784
hidden_size = 128
output_size = 10

W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2 / input_size)
b1 = np.zeros((1, hidden_size))

W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2 / hidden_size)
b2 = np.zeros((1, output_size))

learning_rate = 0.01
epochs = 15
batch_size = 128

# 7. Activation functions
def relu(Z):
    return np.maximum(0, Z)

def softmax(Z):
    Z = Z - np.max(Z, axis=1, keepdims=True)
    exp_values = np.exp(Z)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)

# 8. Training
print("Starting neural network training...\n")

for epoch in range(epochs):

    indices = np.random.permutation(len(X_train))
    X_train = X_train[indices]
    Y_train = Y_train[indices]

    total_loss = 0

    for start in range(0, len(X_train), batch_size):

        X_batch = X_train[start:start + batch_size]
        Y_batch = Y_train[start:start + batch_size]

        m = X_batch.shape[0]

        # Forward propagation
        Z1 = X_batch @ W1 + b1
        A1 = relu(Z1)

        Z2 = A1 @ W2 + b2
        A2 = softmax(Z2)

        # Loss
        loss = -np.sum(
            Y_batch * np.log(A2 + 1e-9)
        ) / m

        total_loss += loss * m

        # Backpropagation
        dZ2 = (A2 - Y_batch) / m
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = dZ2 @ W2.T
        dZ1 = dA1 * (Z1 > 0)

        dW1 = X_batch.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # Update weights and biases
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

    # Training accuracy
    A1_train = relu(X_train @ W1 + b1)
    A2_train = softmax(A1_train @ W2 + b2)

    predictions = np.argmax(A2_train, axis=1)
    actual = np.argmax(Y_train, axis=1)

    accuracy = np.mean(predictions == actual) * 100

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {total_loss / len(X_train):.4f} | "
        f"Accuracy: {accuracy:.2f}%"
    )

# 9. Test evaluation
A1_test = relu(X_test @ W1 + b1)
A2_test = softmax(A1_test @ W2 + b2)

test_predictions = np.argmax(A2_test, axis=1)
test_accuracy = np.mean(test_predictions == y_test) * 100

print("\nFinal Results")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print(f"Test Accuracy: {test_accuracy:.2f}%")

print("\nNeural network training completed!")

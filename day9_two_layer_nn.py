
import numpy as np

# ==========================================
# DAY 9: TWO-LAYER NEURAL NETWORK FROM SCRATCH
# Forward Propagation + Backpropagation
# ==========================================

# 1. Create XOR dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

Y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)

# 2. Initialize parameters
np.random.seed(42)

input_size = 2
hidden_size = 4
output_size = 1

W1 = np.random.randn(input_size, hidden_size)
b1 = np.zeros((1, hidden_size))

W2 = np.random.randn(hidden_size, output_size)
b2 = np.zeros((1, output_size))

learning_rate = 0.5
epochs = 10000
m = X.shape[0]


# 3. Activation functions
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(a):
    return a * (1 - a)


# 4. Training loop
for epoch in range(epochs):

    # FORWARD PROPAGATION

    # Hidden layer
    Z1 = np.dot(X, W1) + b1
    A1 = np.tanh(Z1)

    # Output layer
    Z2 = np.dot(A1, W2) + b2
    A2 = sigmoid(Z2)

    # Calculate binary cross-entropy loss
    epsilon = 1e-8

    loss = -np.mean(
        Y * np.log(A2 + epsilon)
        + (1 - Y) * np.log(1 - A2 + epsilon)
    )

    # BACKPROPAGATION

    # Output layer gradients
    dZ2 = (A2 - Y) / m
    dW2 = np.dot(A1.T, dZ2)
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    # Hidden layer gradients
    dA1 = np.dot(dZ2, W2.T)
    dZ1 = dA1 * (1 - A1 ** 2)

    dW1 = np.dot(X.T, dZ1)
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    # UPDATE PARAMETERS
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    # Display training progress
    if epoch % 2000 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.6f}")


# 5. Final predictions
print("\nFinal Predictions:")

Z1 = np.dot(X, W1) + b1
A1 = np.tanh(Z1)

Z2 = np.dot(A1, W2) + b2
predictions = sigmoid(Z2)

predicted_classes = (predictions >= 0.5).astype(int)

print("Actual values:")
print(Y.astype(int))

print("\nPredicted probabilities:")
print(predictions.round(4))

print("\nPredicted classes:")
print(predicted_classes)

# 6. Calculate accuracy
accuracy = np.mean(predicted_classes == Y) * 100

print(f"\nFinal Accuracy: {accuracy:.2f}%")
print("\nDay 9 Neural Network Training Completed!")

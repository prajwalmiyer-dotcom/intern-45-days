
import numpy as np
import matplotlib.pyplot as plt

# 1. Create a small dataset
np.random.seed(42)

class_0 = np.random.randn(50, 2) + np.array([2, 2])
class_1 = np.random.randn(50, 2) + np.array([5, 5])

X = np.vstack((class_0, class_1))
y = np.array([0] * 50 + [1] * 50)

# 2. Standardize the features
mean = X.mean(axis=0)
std = X.std(axis=0)
X = (X - mean) / std

# 3. Initialize model parameters
weights = np.zeros(2)
bias = 0.0

learning_rate = 0.1
epochs = 1000
m = len(y)

# 4. Sigmoid function
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

# 5. Train using Gradient Descent
for epoch in range(epochs):

    linear_output = np.dot(X, weights) + bias
    predictions = sigmoid(linear_output)

    dw = np.dot(X.T, (predictions - y)) / m
    db = np.sum(predictions - y) / m

    weights -= learning_rate * dw
    bias -= learning_rate * db

    if epoch % 100 == 0:
        loss = -np.mean(
            y * np.log(predictions + 1e-9)
            + (1 - y) * np.log(1 - predictions + 1e-9)
        )
        print(f"Epoch {epoch}, Loss: {loss:.4f}")

# 6. Make predictions
final_predictions = sigmoid(np.dot(X, weights) + bias) >= 0.5

accuracy = np.mean(final_predictions == y) * 100
print(f"\nModel Accuracy: {accuracy:.2f}%")

# 7. Plot the decision boundary
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200)
)

grid = np.c_[xx.ravel(), yy.ravel()]
probabilities = sigmoid(np.dot(grid, weights) + bias)
probabilities = probabilities.reshape(xx.shape)

plt.figure(figsize=(8, 6))

plt.contourf(xx, yy, probabilities, levels=[0, 0.5, 1], alpha=0.2)
plt.contour(xx, yy, probabilities, levels=[0.5], colors="black")

plt.scatter(X[y == 0, 0], X[y == 0, 1], label="Class 0")
plt.scatter(X[y == 1, 0], X[y == 1, 1], label="Class 1")

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Logistic Regression Decision Boundary")
plt.legend()
plt.show()


import numpy as np
import matplotlib.pyplot as plt

# 1. Prepare sample data
X = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 5, 4, 5], dtype=float)

# 2. Initialize parameters
m = 0
b = 0

learning_rate = 0.01
iterations = 1000
n = len(X)

cost_history = []

# 3. Gradient Descent
for i in range(iterations):

    # Predictions
    y_pred = m * X + b

    # Calculate errors
    error = y_pred - y

    # Calculate gradients
    dm = (1 / n) * np.sum(error * X)
    db = (1 / n) * np.sum(error)

    # Update parameters
    m = m - learning_rate * dm
    b = b - learning_rate * db

    # Calculate cost
    cost = (1 / (2 * n)) * np.sum(error ** 2)
    cost_history.append(cost)

# 4. Display results
print("Training Completed!")
print("Slope (m):", m)
print("Intercept (b):", b)
print("Initial Cost:", cost_history[0])
print("Final Cost:", cost_history[-1])

# 5. Plot the cost graph
plt.plot(cost_history)
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.title("Cost Reduction using Gradient Descent")
plt.grid(True)
plt.show()

# 6. Plot regression line
plt.scatter(X, y, label="Actual Data")
plt.plot(X, m * X + b, color="red", label="Regression Line")
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Linear Regression using NumPy")
plt.legend()
plt.grid(True)
plt.show()
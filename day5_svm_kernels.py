
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# 1. Create a toy dataset
X, y = make_moons(
    n_samples=500,
    noise=0.20,
    random_state=42
)

# 2. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# 3. Create three SVM models
models = {
    "Linear": SVC(kernel="linear"),
    "Polynomial": SVC(kernel="poly", degree=3),
    "RBF": SVC(kernel="rbf")
}

# 4. Train and compare the models
for name, model in models.items():

    # Scale data and train the SVM
    pipeline = make_pipeline(StandardScaler(), model)
    pipeline.fit(X_train, y_train)

    # Make predictions
    predictions = pipeline.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, predictions)

    print(name, "Kernel Accuracy:", round(accuracy * 100, 2), "%")

    # 5. Visualize decision boundary
    plt.figure(figsize=(6, 4))

    plt.scatter(
        X_test[:, 0],
        X_test[:, 1],
        c=predictions,
        cmap="coolwarm",
        edgecolors="black"
    )

    plt.title(name + " Kernel - SVM")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.show()

# 6. Explain when to use each kernel
print("\nWHEN TO USE EACH KERNEL:")
print("Linear: When data is approximately linearly separable.")
print("Polynomial: When data has polynomial relationships.")
print("RBF: When data has complex non-linear patterns.")

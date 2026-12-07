
import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load the dataset
data = load_breast_cancer()
X = data.data
y = data.target

# 2. Split data into training, validation and testing sets
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

# 3. Create the two models
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    )
}

results = {}

# 4. Train and compare using cross-validation and validation data
for name, model in models.items():
    print("\n------------------------------")
    print(name)
    print("------------------------------")

    # Cross-validation on training data
    cv_scores = cross_val_score(
        model, X_train, y_train, cv=5, scoring="accuracy"
    )

    print("Cross-validation scores:", np.round(cv_scores, 3))
    print("Average CV accuracy:", round(cv_scores.mean(), 3))

    # Train the model
    model.fit(X_train, y_train)

    # Validate the model
    val_predictions = model.predict(X_val)
    val_accuracy = accuracy_score(y_val, val_predictions)

    print("Validation accuracy:", round(val_accuracy, 3))

    results[name] = {
        "model": model,
        "accuracy": val_accuracy
    }

# 5. Select the model with better validation accuracy
best_name = max(results, key=lambda name: results[name]["accuracy"])
best_model = results[best_name]["model"]

print("\nBest model:", best_name)

# 6. Final evaluation on unseen test data
test_predictions = best_model.predict(X_test)

print("Final test accuracy:", round(
    accuracy_score(y_test, test_predictions), 3
))

print("\nClassification Report:")
print(classification_report(
    y_test, test_predictions, target_names=data.target_names
))

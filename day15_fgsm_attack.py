
import os
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

# DAY 15: FGSM ADVERSARIAL ATTACK

np.random.seed(42)
torch.manual_seed(42)

DATA_FILE = "mnist.npz"
MODEL_FILE = "day14_pytorch_model.pth"

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        "mnist.npz not found. Keep it inside your internship folder."
    )

data = np.load(DATA_FILE)

X_train = (
    data["x_train"][:5000]
    .astype(np.float32)
    .reshape(-1, 784) / 255.0
)
y_train = data["y_train"][:5000].astype(np.int64)

X_test = (
    data["x_test"][:1000]
    .astype(np.float32)
    .reshape(-1, 784) / 255.0
)
y_test = data["y_test"][:1000].astype(np.int64)

print("=" * 55)
print("DAY 15 - FGSM ADVERSARIAL ATTACK")
print("=" * 55)


# 1. DEFINE NEURAL NETWORK

class MNISTClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(784, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.network(x)


model = MNISTClassifier()
checkpoint_loaded = False

# Try loading the Day 14 model
if os.path.exists(MODEL_FILE):
    try:
        model.load_state_dict(
            torch.load(MODEL_FILE, map_location="cpu")
        )
        checkpoint_loaded = True
        print("\nDay 14 model loaded successfully.")

    except Exception as error:
        print("\nCould not load Day 14 model:", error)
        print("Training a fresh model instead.")


# 2. TRAIN MODEL IF DAY 14 MODEL IS NOT AVAILABLE

if not checkpoint_loaded:

    print("\nTraining a fresh MNIST classifier...")

    train_inputs = torch.tensor(X_train, dtype=torch.float32)
    train_labels = torch.tensor(y_train, dtype=torch.long)

    dataset = TensorDataset(train_inputs, train_labels)

    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=True
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(5):

        model.train()
        total_loss = 0

        for images, labels in loader:

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(images)

        average_loss = total_loss / len(dataset)

        print(
            f"Epoch {epoch + 1}/5 | "
            f"Training Loss: {average_loss:.4f}"
        )


# 3. EVALUATE ORIGINAL MODEL

model.eval()

test_inputs = torch.tensor(X_test, dtype=torch.float32)
test_labels = torch.tensor(y_test, dtype=torch.long)

with torch.no_grad():
    clean_outputs = model(test_inputs)
    clean_predictions = clean_outputs.argmax(dim=1)

clean_correct = clean_predictions.eq(test_labels)
clean_correct_count = int(clean_correct.sum().item())

clean_accuracy = clean_correct_count / len(test_labels)

print(f"\nOriginal Test Accuracy: {clean_accuracy * 100:.2f}%")


# 4. CALCULATE INPUT GRADIENTS

criterion = nn.CrossEntropyLoss()

attack_inputs = test_inputs.clone().detach()
attack_inputs.requires_grad_(True)

model.zero_grad()

outputs = model(attack_inputs)
loss = criterion(outputs, test_labels)

loss.backward()

data_grad = attack_inputs.grad.detach()

print("Input gradients calculated successfully.")


# 5. FGSM ATTACK FUNCTION

def fgsm_attack(images, epsilon, gradients):

    # Get the sign of each gradient
    sign_gradients = gradients.sign()

    # Add small perturbations to the original image
    perturbed_images = images + epsilon * sign_gradients

    # Keep pixel values between 0 and 1
    perturbed_images = torch.clamp(
        perturbed_images, 0, 1
    )

    return perturbed_images


# 6. TEST DIFFERENT EPSILON VALUES

EPSILONS = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]

results = []

adversarial_images_max = None
adversarial_predictions_max = None

print("\nFGSM ATTACK RESULTS")
print("-" * 55)

for epsilon in EPSILONS:

    adversarial_images = fgsm_attack(
        attack_inputs.detach(),
        epsilon,
        data_grad
    )

    with torch.no_grad():
        outputs = model(adversarial_images)
        adversarial_predictions = outputs.argmax(dim=1)

    correct_count = int(
        adversarial_predictions.eq(test_labels).sum().item()
    )

    adversarial_accuracy = correct_count / len(test_labels)

    successful_attacks = int(
        (
            clean_correct
            & adversarial_predictions.ne(test_labels)
        ).sum().item()
    )

    if clean_correct_count > 0:
        attack_success_rate = (
            successful_attacks / clean_correct_count
        )
    else:
        attack_success_rate = 0.0

    results.append({
        "epsilon": epsilon,
        "clean_accuracy_percent": clean_accuracy * 100,
        "adversarial_accuracy_percent": adversarial_accuracy * 100,
        "attack_success_rate_percent": attack_success_rate * 100,
        "clean_correct_samples": clean_correct_count,
        "successful_attacks": successful_attacks
    })

    print(
        f"Epsilon: {epsilon:.2f} | "
        f"Adversarial Accuracy: {adversarial_accuracy * 100:.2f}% | "
        f"Attack Success Rate: {attack_success_rate * 100:.2f}%"
    )

    if epsilon == EPSILONS[-1]:
        adversarial_images_max = adversarial_images.detach()
        adversarial_predictions_max = adversarial_predictions.detach()


# 7. SAVE EXPERIMENT LOG

with open(
    "day15_fgsm_experiment_log.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    fieldnames = [
        "epsilon",
        "clean_accuracy_percent",
        "adversarial_accuracy_percent",
        "attack_success_rate_percent",
        "clean_correct_samples",
        "successful_attacks"
    ]

    writer = csv.DictWriter(file, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(results)

print("\nExperiment log saved successfully.")


# 8. CREATE ACCURACY COMPARISON GRAPH

epsilons = [r["epsilon"] for r in results]

accuracies = [
    r["adversarial_accuracy_percent"] for r in results
]

plt.figure(figsize=(8, 5))

plt.plot(
    epsilons,
    accuracies,
    marker="o",
    label="Adversarial Accuracy"
)

plt.xlabel("Epsilon")
plt.ylabel("Test Accuracy (%)")
plt.title("FGSM Attack - Accuracy vs Epsilon")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig("day15_fgsm_accuracy.png")
plt.close()


# 9. DISPLAY ORIGINAL AND ATTACKED IMAGES

successful_indices = torch.where(
    clean_correct
    & adversarial_predictions_max.ne(test_labels)
)[0].tolist()

clean_indices = torch.where(clean_correct)[0].tolist()

selected_indices = successful_indices[:5]

for index in clean_indices:
    if len(selected_indices) >= 5:
        break

    if index not in selected_indices:
        selected_indices.append(index)

if len(selected_indices) < 5:
    selected_indices = list(range(5))

fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for column, index in enumerate(selected_indices):

    original_image = test_inputs[index].numpy().reshape(28, 28)

    attacked_image = (
        adversarial_images_max[index].numpy().reshape(28, 28)
    )

    true_label = int(test_labels[index].item())
    original_prediction = int(clean_predictions[index].item())

    attacked_prediction = int(
        adversarial_predictions_max[index].item()
    )

    axes[0, column].imshow(original_image, cmap="gray")
    axes[0, column].set_title(
        f"Original\nTrue: {true_label}, Pred: {original_prediction}"
    )
    axes[0, column].axis("off")

    axes[1, column].imshow(attacked_image, cmap="gray")
    axes[1, column].set_title(
        f"FGSM\nTrue: {true_label}, Pred: {attacked_prediction}"
    )
    axes[1, column].axis("off")

axes[0, 0].set_ylabel("Original")
axes[1, 0].set_ylabel("Adversarial")

plt.suptitle("Original vs FGSM Images (Epsilon = 0.25)")
plt.tight_layout()

plt.savefig("day15_fgsm_examples.png")
plt.close()


# 10. FINAL SUMMARY

final_result = results[-1]

print("\n" + "=" * 55)
print("DAY 15 FINAL SUMMARY")
print("=" * 55)

print(f"Clean Accuracy: {clean_accuracy * 100:.2f}%")

print(
    "Adversarial Accuracy: "
    f"{final_result['adversarial_accuracy_percent']:.2f}%"
)

print(
    "Attack Success Rate: "
    f"{final_result['attack_success_rate_percent']:.2f}%"
)

print("\nWHY FGSM WORKS:")
print("1. It calculates gradients of loss with respect to input pixels.")
print("2. It changes pixels in the direction that increases the loss.")
print("3. Small coordinated changes can fool the neural network.")
print("4. The model weights remain unchanged; only input pixels change.")

print("\nFILES CREATED:")
print("1. day15_fgsm_experiment_log.csv")
print("2. day15_fgsm_accuracy.png")
print("3. day15_fgsm_examples.png")

print("\nDAY 15 COMPLETED!")


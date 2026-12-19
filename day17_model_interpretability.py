
import csv
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset

# DAY 17: MODEL INTERPRETABILITY
# SALIENCY MAPS AND GRAD-CAM

torch.manual_seed(42)
np.random.seed(42)

print("=" * 60)
print("DAY 17 - MODEL INTERPRETABILITY")
print("=" * 60)

# 1. LOAD MNIST DATASET

if not os.path.exists("mnist.npz"):
    raise FileNotFoundError(
        "mnist.npz is missing. Keep it inside intern-45-days."
    )

data = np.load("mnist.npz")

X_train = data["x_train"][:6000].astype(np.float32) / 255.0
y_train = data["y_train"][:6000].astype(np.int64)

X_test = data["x_test"][:1000].astype(np.float32) / 255.0
y_test = data["y_test"][:1000].astype(np.int64)

X_train = torch.tensor(X_train).unsqueeze(1)
y_train = torch.tensor(y_train)

X_test = torch.tensor(X_test).unsqueeze(1)
y_test = torch.tensor(y_test)

train_dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

print("\nMNIST dataset loaded successfully.")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# 2. BUILD CNN MODEL

class CNNClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):

        x = F.relu(self.conv1(x))
        x = self.pool(x)

        x = F.relu(self.conv2(x))

        x = self.pool(x)

        x = torch.flatten(x, 1)

        x = F.relu(self.fc1(x))

        return self.fc2(x)


model = CNNClassifier()

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\nCNN model created successfully.")


# 3. TRAIN CNN MODEL

print("\nTraining CNN model...")

epochs = 5

for epoch in range(epochs):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

    average_loss = total_loss / total
    accuracy = 100 * correct / total

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {average_loss:.4f} | "
        f"Accuracy: {accuracy:.2f}%"
    )


# 4. EVALUATE MODEL

model.eval()

with torch.no_grad():

    test_outputs = model(X_test)

    test_predictions = test_outputs.argmax(dim=1)

    test_accuracy = (
        test_predictions == y_test
    ).float().mean().item() * 100

print(f"\nTest Accuracy: {test_accuracy:.2f}%")


# 5. SELECT CORRECTLY CLASSIFIED IMAGES

correct_indices = torch.where(
    test_predictions == y_test
)[0]

if len(correct_indices) == 0:
    raise RuntimeError(
        "No correctly classified images found."
    )

selected_indices = correct_indices[:5]

print("\nSelected images for interpretability analysis:")


# 6. SALIENCY MAP FUNCTION

def generate_saliency(image, target_class):

    model.zero_grad()

    input_image = image.clone().detach()
    input_image.requires_grad_(True)

    output = model(input_image)

    score = output[0, target_class]

    score.backward()

    saliency = input_image.grad.detach().abs()

    # Maximum gradient across the input channels
    saliency = saliency.max(dim=1)[0]

    # Normalize values between 0 and 1
    saliency = saliency - saliency.min()

    saliency = saliency / (saliency.max() + 1e-8)

    return saliency[0].numpy()


# 7. GRAD-CAM FUNCTION

def generate_gradcam(image, target_class):

    model.zero_grad()

    activations = {}

    gradients = {}

    def forward_hook(module, input, output):
        activations["value"] = output

    def backward_hook(module, grad_input, grad_output):
        gradients["value"] = grad_output[0]

    forward_handle = model.conv2.register_forward_hook(
        forward_hook
    )

    backward_handle = model.conv2.register_full_backward_hook(
        backward_hook
    )

    output = model(image)

    score = output[0, target_class]

    score.backward()

    feature_maps = activations["value"].detach()

    grads = gradients["value"].detach()

    # Average gradients across spatial dimensions
    weights = grads.mean(dim=(2, 3), keepdim=True)

    # Weighted combination of feature maps
    cam = (weights * feature_maps).sum(dim=1, keepdim=True)

    # Keep positive contributions
    cam = F.relu(cam)

    # Resize heatmap to original image dimensions
    cam = F.interpolate(
        cam,
        size=(28, 28),
        mode="bilinear",
        align_corners=False
    )

    cam = cam.squeeze().cpu().numpy()

    cam = cam - cam.min()

    cam = cam / (cam.max() + 1e-8)

    forward_handle.remove()
    backward_handle.remove()

    return cam


# 8. GENERATE VISUALIZATIONS

fig, axes = plt.subplots(3, 5, figsize=(15, 9))

records = []

print("\nGenerating saliency maps and Grad-CAM...")

for column, index in enumerate(selected_indices):

    image = X_test[index:index + 1]

    true_label = int(y_test[index].item())

    model.zero_grad()

    output = model(image)

    predicted_label = int(output.argmax(dim=1).item())

    # Generate saliency map
    saliency = generate_saliency(
        image,
        predicted_label
    )

    # Generate Grad-CAM
    gradcam = generate_gradcam(
        image,
        predicted_label
    )

    original = image.squeeze().numpy()

    # Original image
    axes[0, column].imshow(
        original,
        cmap="gray"
    )

    axes[0, column].set_title(
        f"True: {true_label}\nPredicted: {predicted_label}"
    )

    # Saliency map
    axes[1, column].imshow(
        saliency,
        cmap="hot"
    )

    axes[1, column].set_title("Saliency Map")

    # Grad-CAM overlay
    axes[2, column].imshow(
        original,
        cmap="gray"
    )

    axes[2, column].imshow(
        gradcam,
        cmap="jet",
        alpha=0.45
    )

    axes[2, column].set_title("Grad-CAM")

    for row in range(3):
        axes[row, column].axis("off")

    records.append([
        int(index),
        true_label,
        predicted_label,
        "Correct",
    ])

    print(
        f"Image {index} | "
        f"True: {true_label} | "
        f"Predicted: {predicted_label}"
    )


axes[0, 0].set_ylabel("Original")
axes[1, 0].set_ylabel("Saliency")
axes[2, 0].set_ylabel("Grad-CAM")

plt.suptitle(
    "CNN Model Interpretability - MNIST",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "day17_interpretability.png",
    dpi=150
)

plt.close()


# 9. SAVE EXPERIMENT LOG

with open(
    "day17_interpretability_results.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Image Index",
        "True Label",
        "Predicted Label",
        "Prediction Status"
    ])

    writer.writerows(records)


# 10. SAVE MODEL

torch.save(
    model.state_dict(),
    "day17_cnn_model.pth"
)


# 11. FINAL SUMMARY

print("\n" + "=" * 60)
print("DAY 17 FINAL SUMMARY")
print("=" * 60)

print(f"Test Accuracy: {test_accuracy:.2f}%")

print("Generated saliency maps successfully.")
print("Generated Grad-CAM visualizations successfully.")

print("\nFILES CREATED:")
print("1. day17_interpretability.png")
print("2. day17_interpretability_results.csv")
print("3. day17_cnn_model.pth")

print("\nDAY 17 COMPLETED!")


import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import csv
import os

print("=" * 60)
print("DAY 18 - NUMPY CONVOLUTION AND PYTORCH CNN")
print("=" * 60)

# --------------------------------------------------
# PART 1: CONVOLUTION USING NUMPY
# --------------------------------------------------

def convolution2d(image, kernel):
    image_height, image_width = image.shape
    kernel_height, kernel_width = kernel.shape

    output_height = image_height - kernel_height + 1
    output_width = image_width - kernel_width + 1

    output = np.zeros((output_height, output_width))

    for i in range(output_height):
        for j in range(output_width):
            region = image[
                i:i + kernel_height,
                j:j + kernel_width
            ]

            output[i, j] = np.sum(region * kernel)

    return output


image = np.array([
    [1, 2, 3, 4, 5],
    [6, 7, 8, 9, 10],
    [11, 12, 13, 14, 15],
    [16, 17, 18, 19, 20],
    [21, 22, 23, 24, 25]
], dtype=float)

kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
], dtype=float)

result = convolution2d(image, kernel)

print("\nPART 1: NUMPY CONVOLUTION")
print("Input Image:")
print(image)

print("\nConvolution Kernel:")
print(kernel)

print("\nConvolution Output:")
print(result)

# --------------------------------------------------
# PART 2: LOAD CIFAR-10 DATASET
# --------------------------------------------------

print("\nDownloading/loading CIFAR-10 dataset...")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

train_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# Use smaller subsets to make CPU training manageable
train_dataset = Subset(train_dataset, range(5000))
test_dataset = Subset(test_dataset, range(1000))

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

classes = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))

# --------------------------------------------------
# PART 3: BUILD CNN MODEL
# --------------------------------------------------

class SmallCNN(nn.Module):

    def __init__(self):
        super(SmallCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = SmallCNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\nCNN model created successfully.")
print("Device:", device)

# --------------------------------------------------
# PART 4: TRAIN CNN
# --------------------------------------------------

epochs = 5
training_losses = []

print("\nStarting CNN training...")

for epoch in range(epochs):

    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    average_loss = running_loss / len(train_loader)

    training_losses.append(average_loss)

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Training Loss: {average_loss:.4f}"
    )

# --------------------------------------------------
# PART 5: TEST MODEL
# --------------------------------------------------

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print("\nCNN TEST RESULTS")
print("-" * 40)
print("Correct Predictions:", correct)
print("Total Test Images:", total)
print(f"Test Accuracy: {accuracy:.2f}%")

# --------------------------------------------------
# PART 6: SAVE EXPERIMENT LOG
# --------------------------------------------------

with open(
    "day18_experiment_log.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow(["Epoch", "Training Loss"])

    for epoch, loss in enumerate(training_losses, 1):
        writer.writerow([epoch, loss])

print("\nExperiment log saved.")

# --------------------------------------------------
# PART 7: PLOT TRAINING LOSS
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, epochs + 1),
    training_losses,
    marker="o"
)

plt.title("CNN Training Loss on CIFAR-10")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.grid(True)

plt.savefig("day18_training_loss.png")

plt.show()

# Save trained model locally
torch.save(model.state_dict(), "day18_cnn_model.pth")

print("\nModel saved successfully.")

print("\n" + "=" * 60)
print("DAY 18 COMPLETED!")
print("=" * 60)


# Day 18 - NumPy Convolution and PyTorch CNN

## Objective
To implement a convolution operation manually using NumPy and build a Convolutional Neural Network using PyTorch on the CIFAR-10 dataset.

## NumPy Convolution
Convolution is an operation used in image processing to extract important features from images.

A small matrix called a kernel or filter moves across the input image. At every position, corresponding values are multiplied and added to produce an output value.

## CNN Implementation
A Convolutional Neural Network was developed using PyTorch.

The model contains:
- Convolutional layers
- ReLU activation functions
- Max pooling layers
- Fully connected layers
- Softmax-based classification through the final logits and cross-entropy loss

## Dataset
CIFAR-10 contains 10 different image classes, including airplanes, cars, birds, cats, dogs and trucks.

A subset of 5,000 training images and 1,000 testing images was used.

## Training
The model was trained using the Adam optimizer and Cross Entropy Loss for 5 epochs.

## Results
The training loss was recorded for every epoch. Test accuracy was calculated to evaluate the model's performance.

## Conclusion
This experiment demonstrated how convolution extracts image features and how CNNs learn to classify images. NumPy helped understand convolution mathematically, while PyTorch made it possible to build and train a CNN efficiently.

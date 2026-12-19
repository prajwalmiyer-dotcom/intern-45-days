
# Day 17 - Model Interpretability

## 1. Objective

To understand how an image classification model makes predictions using saliency maps and Grad-CAM visualization techniques.

## 2. What is Model Interpretability?

Model interpretability helps us understand how a machine learning model makes its decisions.

It provides insights into which image pixels or regions influence the model's prediction.

## 3. What is a Saliency Map?

A saliency map is a visualization that highlights important pixels in an image.

It uses gradients of the predicted class score with respect to the input pixels.

Bright regions indicate pixels that have a stronger influence on the prediction.

## 4. What is Grad-CAM?

Grad-CAM stands for Gradient-weighted Class Activation Mapping.

It uses gradients flowing into a convolutional layer to identify important image regions.

It generates a heatmap showing which areas contributed positively to the selected class prediction.

## 5. How Saliency Maps Work

1. Give an image to the trained model.
2. Obtain the predicted class.
3. Calculate gradients with respect to input pixels.
4. Calculate the importance of each pixel.
5. Normalize the values.
6. Display the saliency heatmap.

## 6. How Grad-CAM Works

1. Pass an image through the CNN.
2. Obtain feature maps from the last convolutional layer.
3. Calculate gradients for the predicted class.
4. Calculate weights by averaging the gradients.
5. Combine the feature maps using these weights.
6. Apply ReLU and resize the heatmap.
7. Overlay the heatmap on the original image.

## 7. What Does the Model Look At?

The original images show the handwritten digits.

Saliency maps highlight individual pixels that influence the prediction.

Grad-CAM highlights broader image regions that contribute to the predicted class.

The visualizations help identify whether the model focuses on the digit's shape and important strokes or on irrelevant background regions.

Actual observations should be based on the generated visualizations.

## 8. Evaluation

A CNN was trained using the MNIST handwritten-digit dataset.

The model was evaluated using test accuracy.

Five correctly classified images were selected for saliency and Grad-CAM visualization.

The generated heatmaps were compared with the original images.

## 9. Conclusion

Successfully implemented saliency maps and Grad-CAM using PyTorch.

Learned how gradients can explain image classification predictions and how visualization techniques help understand the important image regions used by a neural network.

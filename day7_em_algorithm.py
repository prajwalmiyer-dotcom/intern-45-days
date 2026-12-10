
# DAY 7: EXPECTATION-MAXIMIZATION ALGORITHM
# Gaussian Mixture Model vs K-Means Clustering

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# --------------------------------------------------
# 1. CREATE A SAMPLE DATASET
# --------------------------------------------------

X, y_true = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.2,
    random_state=42
)

print("Dataset created successfully!")
print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])

# --------------------------------------------------
# 2. APPLY GAUSSIAN MIXTURE MODEL (EM ALGORITHM)
# --------------------------------------------------

gmm = GaussianMixture(
    n_components=3,
    random_state=42
)

gmm.fit(X)

# Predict cluster labels
gmm_labels = gmm.predict(X)

# Calculate responsibilities
responsibilities = gmm.predict_proba(X)

print("\nGAUSSIAN MIXTURE MODEL")
print("Number of clusters:", gmm.n_components)
print("First 10 cluster predictions:", gmm_labels[:10])

print("\nResponsibilities for first 5 samples:")
print(np.round(responsibilities[:5], 3))

print(
    "GMM Silhouette Score:",
    round(silhouette_score(X, gmm_labels), 3)
)

# --------------------------------------------------
# 3. APPLY K-MEANS FOR COMPARISON
# --------------------------------------------------

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X)

print("\nK-MEANS CLUSTERING")
print("First 10 cluster predictions:", kmeans_labels[:10])

print(
    "K-Means Silhouette Score:",
    round(silhouette_score(X, kmeans_labels), 3)
)

# --------------------------------------------------
# 4. VISUALIZE BOTH ALGORITHMS
# --------------------------------------------------

plt.figure(figsize=(12, 5))

# GMM visualization
plt.subplot(1, 2, 1)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=gmm_labels,
    cmap="viridis",
    s=30
)

plt.title("Gaussian Mixture Model (EM)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

# K-Means visualization
plt.subplot(1, 2, 2)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=kmeans_labels,
    cmap="viridis",
    s=30
)

plt.title("K-Means Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.tight_layout()
plt.savefig("day7_em_visualization.png")
plt.show()

# --------------------------------------------------
# 5. FINAL SUMMARY
# --------------------------------------------------

print("\nDAY 7 COMPLETED SUCCESSFULLY!")

print("Expectation-Maximization: Completed")
print("Gaussian Mixture Model: Completed")
print("Responsibilities: Calculated")
print("K-Means Comparison: Completed")
print("Visualization: Generated")

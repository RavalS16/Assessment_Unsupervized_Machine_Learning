
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

np.random.seed(42)

# Create customer dataset
df = pd.DataFrame({
    "monthly_orders": np.random.randint(1, 30, 180),
    "avg_spend": np.random.uniform(100, 1500, 180),
    "avg_rating": np.random.uniform(1, 5, 180)
})

print("Customer Dataset:")
print(df.head())

# Standardise features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# Elbow Method
inertia = []

for k in range(2, 10):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)
    inertia.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(2, 10), inertia, marker="o")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Customer Segmentation")
plt.xticks(range(2, 10))
plt.grid(True)
plt.savefig("section_d_elbow.png")
plt.show()

# Select k after inspecting the Elbow graph
optimal_k = 3

kmeans = KMeans(
    n_clusters=optimal_k,
    random_state=42,
    n_init=10
)

df["cluster"] = kmeans.fit_predict(X_scaled)

# Print cluster counts
print("\nCustomer Count in Each Cluster:")
print(df["cluster"].value_counts().sort_index())

# Convert centroids to original feature scale
centroids = scaler.inverse_transform(kmeans.cluster_centers_)

centroid_df = pd.DataFrame(
    centroids,
    columns=["monthly_orders", "avg_spend", "avg_rating"]
)

print("\nCluster Centroids:")
print(centroid_df.round(2))

# PCA visualisation
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 5))

for cluster in sorted(df["cluster"].unique()):

    plt.scatter(
        X_pca[df["cluster"] == cluster, 0],
        X_pca[df["cluster"] == cluster, 1],
        label=f"Cluster {cluster}"
    )

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Customer Segmentation using K-Means and PCA")
plt.legend()
plt.grid(True)
plt.savefig("section_d_pca.png")
plt.show()

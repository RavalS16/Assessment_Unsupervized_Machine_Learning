
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

np.random.seed(42)

group1 = np.column_stack([
    np.random.randint(1, 6, 60),
    np.random.normal(250, 40, 60),
    np.random.normal(4.5, 0.2, 60)
])

group2 = np.column_stack([
    np.random.randint(8, 16, 60),
    np.random.normal(600, 80, 60),
    np.random.normal(4.0, 0.3, 60)
])

group3 = np.column_stack([
    np.random.randint(18, 31, 60),
    np.random.normal(1100, 120, 60),
    np.random.normal(4.7, 0.15, 60)
])

data = np.vstack([group1, group2, group3])

df = pd.DataFrame(data, columns=[
    "monthly_orders",
    "avg_order_value",
    "avg_delivery_rating"
])

df["monthly_orders"] = df["monthly_orders"].astype(int)
df["avg_delivery_rating"] = df["avg_delivery_rating"].clip(1, 5)

print("Customer Dataset:")
print(df.head())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

inertia_values = []

for k in range(2, 10):
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)
    inertia_values.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(2, 10), inertia_values, marker="o")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.xticks(range(2, 10))
plt.grid(True)
plt.savefig("elbow_method.png")
plt.show()

# Based on the visible elbow, select k = 3
optimal_k = 3

final_model = KMeans(
    n_clusters=optimal_k,
    random_state=42,
    n_init=10
)

df["cluster"] = final_model.fit_predict(X_scaled)

print("\nCustomer Count in Each Cluster:")
print(df["cluster"].value_counts().sort_index())

centroids = scaler.inverse_transform(final_model.cluster_centers_)

centroid_df = pd.DataFrame(
    centroids,
    columns=[
        "monthly_orders",
        "avg_order_value",
        "avg_delivery_rating"
    ]
)

print("\nCluster Centroids:")
print(centroid_df.round(2))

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
plt.savefig("pca_clusters.png")
plt.show()

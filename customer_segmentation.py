"""Task-02: Group retail customers with K-means clustering."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["Annual Income (k$)", "Spending Score (1-100)"]


def main():
    data = pd.read_csv("Mall_Customers.csv")

    # Scale the features so both count equally in distance calculations
    scaled = StandardScaler().fit_transform(data[FEATURES])

    # Try different numbers of clusters
    k_values = range(2, 11)
    inertias, scores = [], []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(scaled)
        inertias.append(model.inertia_)
        scores.append(silhouette_score(scaled, labels))

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(k_values, inertias, marker="o")
    left.set(title="Elbow method", xlabel="Number of clusters", ylabel="Inertia")
    right.plot(k_values, scores, marker="o")
    right.set(title="Silhouette score", xlabel="Number of clusters", ylabel="Score")
    fig.tight_layout()
    fig.savefig("choosing_k.png", dpi=150)

    # Use the number of clusters with the best silhouette score
    best_k = k_values[scores.index(max(scores))]
    model = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    data["Cluster"] = model.fit_predict(scaled)

    print(f"Best number of clusters: {best_k}")
    print(f"Silhouette score: {max(scores):.3f}\n")
    summary = data.groupby("Cluster")[FEATURES].mean().round(1)
    summary["Customers"] = data["Cluster"].value_counts()
    print(summary.to_string())

    plt.figure(figsize=(8, 6))
    for cluster, group in data.groupby("Cluster"):
        plt.scatter(group[FEATURES[0]], group[FEATURES[1]], label=f"Cluster {cluster}")
    plt.xlabel(FEATURES[0])
    plt.ylabel(FEATURES[1])
    plt.title("Customer Segments")
    plt.legend()
    plt.tight_layout()
    plt.savefig("customer_clusters.png", dpi=150)

    data.to_csv("clustered_customers.csv", index=False)


if __name__ == "__main__":
    main()

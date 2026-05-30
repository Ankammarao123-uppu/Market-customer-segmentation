
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


def plot_pca(X_scaled, clusters):
    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(X_scaled)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        pca_data[:, 0], pca_data[:, 1], c=clusters, cmap="tab10", alpha=0.75
    )
    plt.title("Customer Segments in PCA Space")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.colorbar(scatter, label="Cluster")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.savefig("outputs/pca_clusters.png", bbox_inches="tight")
    plt.close()

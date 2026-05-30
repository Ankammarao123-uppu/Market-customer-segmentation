
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt


def perform_clustering(X_scaled, n_clusters=5):
    inertia = []
    for k in range(1, 11):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(X_scaled)
        inertia.append(model.inertia_)

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, 11), inertia, marker="o")
    plt.title("Elbow Method for Optimal k")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.grid(True)
    plt.savefig("outputs/elbow_method.png", bbox_inches="tight")
    plt.close()

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)
    return labels, model

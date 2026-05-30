
import os

from src.data_preprocessing import load_and_preprocess
from src.segmentation import perform_clustering
from src.pca_visualization import plot_pca
from src.cluster_analysis import generate_report

os.makedirs("outputs", exist_ok=True)

if __name__ == "__main__":
    df, X_scaled, scaler = load_and_preprocess("data/mall_customers.csv")
    clusters, model = perform_clustering(X_scaled)
    plot_pca(X_scaled, clusters)
    generate_report(df, clusters)
    print("Project Completed")

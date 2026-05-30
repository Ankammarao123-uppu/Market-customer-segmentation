
import pandas as pd


def generate_report(df, clusters):
    df = df.copy()
    df["Cluster"] = clusters
    summary = df.groupby("Cluster").agg(
        Customers=("CustomerID", "count"),
        Average_Age=("Age", "mean"),
        Average_Income=("Annual Income (k$)", "mean"),
        Average_Spending=("Spending Score (1-100)", "mean")
    )
    summary = summary.round(2)
    summary.to_csv("outputs/cluster_report.csv")
    return summary

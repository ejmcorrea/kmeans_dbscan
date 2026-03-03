
# =====================================================
# IMPORT LIBRARIES
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from itertools import combinations

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv("FamilyIncomeAndExpenditure.csv")  # CHANGE THIS

# =====================================================
# PREPROCESSING
# =====================================================

# Separate columns
num_cols = df.select_dtypes(include=['int64','float64']).columns
cat_cols = df.select_dtypes(include=['object','category']).columns

# Impute missing values
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Handle outliers (IQR clipping)
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[col] = df[col].clip(lower, upper)

# =====================================================
# SCALING
# =====================================================

scaler = StandardScaler()
df_scaled = df.copy()
df_scaled[num_cols] = scaler.fit_transform(df[num_cols])

# =====================================================
# PCA
# =====================================================

pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(df_scaled[num_cols])

print("Number of PCs retained:", X_pca.shape[1])

# =====================================================
# TEST PC1–PC5 WITH k=2–6
# =====================================================

results = []

pc_indices = range(min(5, X_pca.shape[1]))  # PC1–PC5
pc_pairs = list(combinations(pc_indices, 2))

for pc1, pc2 in pc_pairs:
    X_subset = X_pca[:, [pc1, pc2]]
    
    for k in range(2, 4):
        print(f"Processing PC{pc1+1} & PC{pc2+1}, k={k}")
        
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_subset)
        
        score = silhouette_score(X_subset, labels)
        
        results.append({
            "PC1": pc1 + 1,
            "PC2": pc2 + 1,
            "k": k,
            "silhouette": score
        })

# =====================================================
# RESULTS DATAFRAME
# =====================================================

results_df = pd.DataFrame(results)

# Sort descending for best
results_sorted = results_df.sort_values(by="silhouette", ascending=False).reset_index(drop=True)

print("\n==============================")
print("TOP 5 BEST")
print("==============================")
print(results_sorted.head(5))

print("\n==============================")
print("WORST")
print("==============================")
print(results_sorted.tail(1))

# =====================================================
# SELECT TOP 5 + WORST
# =====================================================

top5 = results_sorted.head(5)
worst1 = results_sorted.tail(1)

plot_models = pd.concat([top5, worst1])

# =====================================================
# PLOT ALL MODELS WITH CENTROIDS + POINT BORDERS
# =====================================================

for idx, row in plot_models.iterrows():
    
    pc1 = int(row["PC1"] - 1)
    pc2 = int(row["PC2"] - 1)
    k = int(row["k"])
    score = row["silhouette"]
    
    X_subset = X_pca[:, [pc1, pc2]]
    
    # Train KMeans again
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_subset)
    
    centroids = kmeans.cluster_centers_
    
    plt.figure()
    
    # Plot data points with border
    plt.scatter(
        X_subset[:, 0],
        X_subset[:, 1],
        c=clusters,
        cmap='viridis',
        edgecolor='black',   # 👈 border
        linewidth=0.5,       # thickness of border
        alpha=0.8            # slight transparency
    )
    
    # Plot centroids
    plt.scatter(
        centroids[:, 0],
        centroids[:, 1],
        marker='X',
        s=300,
        c='red',
        edgecolor='black',
        linewidth=1.5
    )
    
    plt.xlabel(f"PC{pc1+1}")
    plt.ylabel(f"PC{pc2+1}")
    plt.title(f"PC{pc1+1} vs PC{pc2+1}, k={k}\nSilhouette = {score:.3f}")
    plt.colorbar(label="Cluster")
    plt.show()
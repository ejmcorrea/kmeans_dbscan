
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
from mpl_toolkits.mplot3d import Axes3D  # for 3D plotting

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv("FamilyIncomeAndExpenditure.csv")  # <<< CHANGE THIS

# =====================================================
# PREPROCESSING
# =====================================================

num_cols = df.select_dtypes(include=['int64','float64']).columns
cat_cols = df.select_dtypes(include=['object','category']).columns

# Impute missing values
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# IQR clipping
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
# DEFINE 4 SPECIFIC PC PAIRS
# =====================================================

pc_pairs = [
    (2, 17),
    (8, 24),
    (21, 26),
    (16, 24)
]

# =====================================================
# RUN KMEANS (k = 2 to 4) AND STORE RESULTS
# =====================================================

results = []

for pc1, pc2 in pc_pairs:
    idx1 = pc1 - 1
    idx2 = pc2 - 1
    
    # Skip if PCA does not contain that many components
    if idx1 >= X_pca.shape[1] or idx2 >= X_pca.shape[1]:
        print(f"Skipping PC{pc1} & PC{pc2} (Not retained in PCA)")
        continue
    
    X_subset = X_pca[:, [idx1, idx2]]
    
    for k in range(2, 5):  # k = 2, 3, 4
        print(f"Processing PC{pc1} & PC{pc2}, k={k}")  # <-- KEEPING PRINT
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_subset)
        score = silhouette_score(X_subset, labels)
        
        results.append({
            "PC1": pc1,
            "PC2": pc2,
            "k": k,
            "silhouette": score
        })

results_df = pd.DataFrame(results)

# =====================================================
# PLOT BEST AND WORST FOR EACH PC PAIR
# =====================================================

for pc1, pc2 in pc_pairs:
    subset = results_df[(results_df["PC1"] == pc1) & (results_df["PC2"] == pc2)]
    
    if subset.empty:
        continue
    
    best_row = subset.loc[subset["silhouette"].idxmax()]
    worst_row = subset.loc[subset["silhouette"].idxmin()]
    
    for row, label in zip([best_row, worst_row], ["Best", "Worst"]):
        k = int(row["k"])
        score = row["silhouette"]
        X_subset = X_pca[:, [pc1-1, pc2-1]]
        
        print(f"Plotting {label} clustering for PC{pc1} & PC{pc2}, k={k}, silhouette={score:.3f}")  # <-- tracking plot
        
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_subset)
        centroids = kmeans.cluster_centers_
        
        plt.figure(figsize=(7,5))
        
        # Data points
        plt.scatter(
            X_subset[:, 0],
            X_subset[:, 1],
            c=clusters,
            cmap='viridis',
            edgecolor='black',
            linewidth=0.5,
            alpha=0.8,
            s=40
        )
        
        # Centroids
        plt.scatter(
            centroids[:, 0],
            centroids[:, 1],
            marker='X',
            s=300,
            c='red',
            edgecolor='black',
            linewidth=1.5
        )
        
        plt.xlabel(f"PC{pc1}")
        plt.ylabel(f"PC{pc2}")
        plt.title(f"{label} clustering: PC{pc1} vs PC{pc2}, k={k}\nSilhouette = {score:.3f}")
        plt.colorbar(label="Cluster")
        plt.show()
        

# =====================================================
# PLOT BEST FOR EACH PC PAIR IN 3D
# =====================================================

for pc1, pc2 in pc_pairs:
    subset = results_df[(results_df["PC1"] == pc1) & (results_df["PC2"] == pc2)]
    if subset.empty:
        continue
    
    # Take the best silhouette clustering
    best_row = subset.loc[subset["silhouette"].idxmax()]
    k = int(best_row["k"])
    score = best_row["silhouette"]
    
    print(f"Plotting 3D Best clustering for PC{pc1} & PC{pc2}, k={k}, silhouette={score:.3f}")
    
    # Take 3 PCs for 3D visualization: PC1, PC2 + next available PC (to form 3D)
    idx1, idx2 = pc1-1, pc2-1
    idx3 = idx2 + 1 if idx2+1 < X_pca.shape[1] else idx1+1  # pick next PC if exists
    X_3d = X_pca[:, [idx1, idx2, idx3]]
    
    # Standardize for KMeans
    X_3d_scaled = StandardScaler().fit_transform(X_3d)
    
    # Run KMeans
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_3d_scaled)
    centroids = kmeans.cluster_centers_
    
    # 3D scatter plot
    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
    
    scatter = ax.scatter(
        X_3d_scaled[:,0],
        X_3d_scaled[:,1],
        X_3d_scaled[:,2],
        c=clusters,
        cmap='viridis',
        s=40,
        alpha=0.8,
        edgecolor='k'
    )
    
    # Plot centroids
    ax.scatter(
        centroids[:,0],
        centroids[:,1],
        centroids[:,2],
        marker='X',
        s=300,
        c='red',
        edgecolor='black',
        linewidth=1.5
    )
    
    ax.set_xlabel(f"PC{pc1} (scaled)")
    ax.set_ylabel(f"PC{pc2} (scaled)")
    ax.set_zlabel(f"PC{idx3+1} (scaled)")
    ax.set_title(f"3D Best clustering: PC{pc1}, PC{pc2}, PC{idx3+1}, k={k}\nSilhouette={score:.3f}")
    
    plt.colorbar(scatter, label='Cluster')
    plt.show()
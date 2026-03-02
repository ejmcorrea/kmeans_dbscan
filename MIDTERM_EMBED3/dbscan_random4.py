
# =====================================================
# IMPORT LIBRARIES
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import pdist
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

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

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
# PRINT PAIRWISE DISTANCE INFO TO GUIDE EPS
# =====================================================

for pc1, pc2 in pc_pairs:
    idx1 = pc1 - 1
    idx2 = pc2 - 1
    if idx1 >= X_pca.shape[1] or idx2 >= X_pca.shape[1]:
        continue
    X_subset = X_pca[:, [idx1, idx2]]
    
    distances = pdist(X_subset)  # pairwise Euclidean distances
    print(f"PC{pc1} & PC{pc2} distances:")
    print(f"  min: {distances.min():.4f}")
    print(f"  max: {distances.max():.4f}")
    print(f"  mean: {distances.mean():.4f}")
    print("-------------------------------")

# =====================================================
# RUN DBSCAN WITH MULTIPLE PARAMS AND STORE RESULTS
# =====================================================

results = []
eps_values = [0.5, 1.0, 1.5, 2.0, 2.5]  # you can now adjust after seeing distances
min_samples_values = [3, 5, 7]

for pc1, pc2 in pc_pairs:
    idx1 = pc1 - 1
    idx2 = pc2 - 1
    
    if idx1 >= X_pca.shape[1] or idx2 >= X_pca.shape[1]:
        print(f"Skipping PC{pc1} & PC{pc2} (Not retained in PCA)")
        continue
    
    X_subset = X_pca[:, [idx1, idx2]]
    
    for eps in eps_values:
        for min_samples in min_samples_values:
            print(f"Processing PC{pc1} & PC{pc2}, eps={eps}, min_samples={min_samples}")
            
            db = DBSCAN(eps=eps, min_samples=min_samples)
            labels = db.fit_predict(X_subset)
            
            # Mask out noise points (-1)
            mask = labels != -1
            unique_labels = np.unique(labels[mask])
            
            if len(unique_labels) < 2:
                print(f"Skipping silhouette: only {len(unique_labels)} cluster(s)")
                continue
            
            score = silhouette_score(X_subset[mask], labels[mask])
            
            results.append({
                "PC1": pc1,
                "PC2": pc2,
                "eps": eps,
                "min_samples": min_samples,
                "silhouette": score
            })

results_df = pd.DataFrame(results)

# =====================================================
# PLOT BEST AND WORST FOR EACH PC PAIR (2D)
# =====================================================

for pc1, pc2 in pc_pairs:
    subset = results_df[(results_df["PC1"] == pc1) & (results_df["PC2"] == pc2)]
    if subset.empty:
        continue
    
    best_row = subset.loc[subset["silhouette"].idxmax()]
    worst_row = subset.loc[subset["silhouette"].idxmin()]
    
    for row, label in zip([best_row, worst_row], ["Best", "Worst"]):
        eps = row["eps"]
        min_samples = row["min_samples"]
        score = row["silhouette"]
        X_subset = X_pca[:, [pc1-1, pc2-1]]
        
        print(f"Plotting {label} clustering for PC{pc1} & PC{pc2}, eps={eps}, min_samples={min_samples}, silhouette={score:.3f}")
        
        db = DBSCAN(eps=eps, min_samples=min_samples)
        labels = db.fit_predict(X_subset)
        
        plt.figure(figsize=(7,5))
        plt.scatter(
            X_subset[:,0],
            X_subset[:,1],
            c=labels,
            cmap='viridis',
            edgecolor='black',
            linewidth=0.5,
            alpha=0.8,
            s=40
        )
        plt.xlabel(f"PC{pc1}")
        plt.ylabel(f"PC{pc2}")
        plt.title(f"{label} DBSCAN: PC{pc1} vs PC{pc2}\neps={eps}, min_samples={min_samples}, silhouette={score:.3f}")
        plt.colorbar(label="Cluster")
        plt.show()

# =====================================================
# PLOT BEST OF EACH PC PAIR IN 3D
# =====================================================

for pc1, pc2 in pc_pairs:
    subset = results_df[(results_df["PC1"] == pc1) & (results_df["PC2"] == pc2)]
    if subset.empty:
        continue
    
    best_row = subset.loc[subset["silhouette"].idxmax()]
    eps = best_row["eps"]
    min_samples = best_row["min_samples"]
    score = best_row["silhouette"]
    
    print(f"3D Plotting best clustering for PC{pc1} & PC{pc2}, eps={eps}, min_samples={min_samples}, silhouette={score:.3f}")
    
    idx1, idx2 = pc1-1, pc2-1
    idx3 = idx2 + 1 if idx2+1 < X_pca.shape[1] else idx1+1
    X_3d = X_pca[:, [idx1, idx2, idx3]]
    
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_3d)
    
    mask = labels != -1
    X_3d_plot = X_3d[mask]
    labels_plot = labels[mask]
    
    if len(np.unique(labels_plot)) < 2:
        print(f"Skipping 3D plot: only {len(np.unique(labels_plot))} cluster(s)")
        continue
    
    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
    
    scatter = ax.scatter(
        X_3d_plot[:,0],
        X_3d_plot[:,1],
        X_3d_plot[:,2],
        c=labels_plot,
        cmap='viridis',
        s=40,
        alpha=0.8,
        edgecolor='k'
    )
    
    ax.set_xlabel(f"PC{pc1}")
    ax.set_ylabel(f"PC{pc2}")
    ax.set_zlabel(f"PC{idx3+1}")
    ax.set_title(f"3D Best DBSCAN: PC{pc1}, PC{pc2}, PC{idx3+1}\neps={eps}, min_samples={min_samples}, silhouette={score:.3f}")
    
    plt.colorbar(scatter, label="Cluster")
    plt.show()
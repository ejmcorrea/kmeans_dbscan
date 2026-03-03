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
from mpl_toolkits.mplot3d import Axes3D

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
# USE ONLY PC1 AND PC2
# =====================================================

pc1, pc2 = 1, 2
idx1, idx2 = pc1-1, pc2-1
X_subset = X_pca[:, [idx1, idx2]]

# =====================================================
# PRINT DISTANCE INFO TO GUIDE EPS
# =====================================================

distances = pdist(X_subset)
print(f"PC{pc1} & PC{pc2} distances:")
print(f"  min: {distances.min():.4f}")
print(f"  max: {distances.max():.4f}")
print(f"  mean: {distances.mean():.4f}")
print("-------------------------------")

# =====================================================
# RUN DBSCAN
# =====================================================

results = []
eps_values = [3, 5, 7, 10]   # increased eps based on distances
min_samples_values = [2, 3, 5]  # smaller min_samples

for eps in eps_values:
    for min_samples in min_samples_values:
        print(f"Processing eps={eps}, min_samples={min_samples}")
        
        db = DBSCAN(eps=eps, min_samples=min_samples)
        labels = db.fit_predict(X_subset)
        
        mask = labels != -1
        unique_labels = np.unique(labels[mask])
        
        if len(unique_labels) < 2:
            print(f"Skipping silhouette: only {len(unique_labels)} cluster(s)")
            continue
        
        score = silhouette_score(X_subset[mask], labels[mask])
        results.append({
            "eps": eps,
            "min_samples": min_samples,
            "silhouette": score
        })

results_df = pd.DataFrame(results)
if results_df.empty:
    print("No valid DBSCAN clusters found. Try adjusting eps or min_samples.")
else:
    # =====================================================
    # PLOT BEST AND WORST 2D
    # =====================================================
    best_row = results_df.loc[results_df["silhouette"].idxmax()]
    worst_row = results_df.loc[results_df["silhouette"].idxmin()]
    
    for row, label in zip([best_row, worst_row], ["Best", "Worst"]):
        eps = row["eps"]
        min_samples = row["min_samples"]
        score = row["silhouette"]
        
        print(f"Plotting {label} clustering, eps={eps}, min_samples={min_samples}, silhouette={score:.3f}")
        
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

# =====================================================
# IMPORT LIBRARIES
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from scipy.spatial.distance import pdist

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv("FamilyIncomeAndExpenditure.csv")  # change if needed

# =====================================================
# PREPROCESSING
# =====================================================

num_cols = df.select_dtypes(include=['int64','float64']).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

scaler = StandardScaler()
df_scaled = scaler.fit_transform(df[num_cols])

# =====================================================
# PCA
# =====================================================

pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(df_scaled)

print("Number of PCs retained:", X_pca.shape[1])

# =====================================================
# FIXED min_samples
# =====================================================

min_samples = 5

# =====================================================
# PC PAIRS TO TEST
# =====================================================

pc_pairs = [
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (2, 17),
    (8, 24),
    (21, 26),
    (16, 24)
]

# =====================================================
# PREPARE SUBPLOTS
# =====================================================

valid_pairs = []

for pc1, pc2 in pc_pairs:
    if pc1-1 < X_pca.shape[1] and pc2-1 < X_pca.shape[1]:
        valid_pairs.append((pc1, pc2))
    else:
        print(f"Skipping PC{pc1} & PC{pc2} (not retained)")

n_plots = len(valid_pairs)
cols = 3
rows = int(np.ceil(n_plots / cols))

fig, axes = plt.subplots(rows, cols, figsize=(15, 5*rows))
axes = axes.flatten()

# =====================================================
# RUN DBSCAN WITH ADAPTIVE eps
# =====================================================

for i, (pc1, pc2) in enumerate(valid_pairs):

    idx1 = pc1 - 1
    idx2 = pc2 - 1
    X_subset = X_pca[:, [idx1, idx2]]

    # -------------------------------------------------
    # Compute adaptive eps
    # -------------------------------------------------
    distances = pdist(X_subset)
    mean_distance = distances.mean()
    eps = mean_distance * 0.6

    print(f"\nPC{pc1} & PC{pc2}")
    print(f"Mean distance: {mean_distance:.4f}")
    print(f"Adaptive eps used: {eps:.4f}")

    # -------------------------------------------------
    # DBSCAN
    # -------------------------------------------------
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_subset)

    unique_clusters = set(labels)
    n_clusters = len(unique_clusters - {-1})
    n_noise = list(labels).count(-1)

    print("Clusters found:", n_clusters)
    print("Noise points:", n_noise)

    # -------------------------------------------------
    # Plot
    # -------------------------------------------------
    axes[i].scatter(
        X_subset[:,0],
        X_subset[:,1],
        c=labels,
        cmap='viridis',
        s=20,
        alpha=0.8
    )

    axes[i].set_title(
        f"PC{pc1} vs PC{pc2}\nClusters={n_clusters}"
    )
    axes[i].set_xlabel(f"PC{pc1}")
    axes[i].set_ylabel(f"PC{pc2}")

# Remove unused subplots
for j in range(i+1, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.show()
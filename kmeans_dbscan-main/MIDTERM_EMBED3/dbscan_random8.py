
# =====================================================
# IMPORT LIBRARIES
# =====================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors
import matplotlib.cm as cm

# =====================================================
# LOAD DATA
# =====================================================
df = pd.read_csv("FamilyIncomeAndExpenditure.csv")  # Change path if needed

# =====================================================
# PREPROCESSING
# =====================================================
num_cols = df.select_dtypes(include=['int64','float64']).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# =====================================================
# SCALE FEATURES
# =====================================================
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df[num_cols])

# =====================================================
# PCA (retain 95% variance)
# =====================================================
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(df_scaled)

print("Number of PCs retained:", X_pca.shape[1])

# =====================================================
# PRINT PC LOADINGS
# =====================================================
loadings = pd.DataFrame(
    pca.components_.T,
    columns=[f'PC{i+1}' for i in range(X_pca.shape[1])],
    index=num_cols
)

print("\n===== PCA LOADINGS (Top 5 features per PC) =====")
for i in range(X_pca.shape[1]):
    print(f"\nPC{i+1} top contributing features:")
    sorted_loadings = loadings[f'PC{i+1}'].abs().sort_values(ascending=False)
    for feature in sorted_loadings.index[:5]:
        val = loadings.loc[feature, f'PC{i+1}']
        print(f"  {feature}: {val:.3f}")

# =====================================================
# DBSCAN SETTINGS
# =====================================================
min_samples = 5
pc_pairs = [
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (2, 7),
    (3, 8),
    (5, 9),
    (6, 10)
]

# =====================================================
# FUNCTION TO COMPUTE K-DISTANCE
# =====================================================
def compute_k_distance(X, k):
    nbrs = NearestNeighbors(n_neighbors=k).fit(X)
    distances, _ = nbrs.kneighbors(X)
    k_distances = np.sort(distances[:, k-1])
    return k_distances

# =====================================================
# RUN DBSCAN PER PAIR
# =====================================================
for pc1, pc2 in pc_pairs:
    idx1, idx2 = pc1-1, pc2-1

    if idx1 >= X_pca.shape[1] or idx2 >= X_pca.shape[1]:
        print(f"Skipping PC{pc1} & PC{pc2} (not available)")
        continue

    X_subset = X_pca[:, [idx1, idx2]]

    # -----------------------------
    # K-DISTANCE PLOT
    # -----------------------------
    k_distances = compute_k_distance(X_subset, min_samples)
    plt.figure(figsize=(6,4))
    plt.plot(k_distances)
    plt.title(f"K-Distance Plot: PC{pc1} vs PC{pc2}")
    plt.xlabel("Points sorted by distance")
    plt.ylabel(f"{min_samples}-distance")
    plt.grid(True)
    plt.show()

    # -----------------------------
    # Choose eps from 90th percentile as heuristic
    # -----------------------------
    eps = k_distances[int(0.9 * len(k_distances))]
    print("\n----------------------------------")
    print(f"Processing PC{pc1} & PC{pc2}")
    print(f"Suggested eps (90th percentile k-distance): {eps:.4f}")

    # -----------------------------
    # RUN DBSCAN
    # -----------------------------
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_subset)

    unique_labels = set(labels)
    n_clusters = len(unique_labels - {-1})
    n_noise = list(labels).count(-1)

    # Silhouette and DB index
    if n_clusters >= 2:
        mask = labels != -1
        if mask.sum() > 1 and len(set(labels[mask])) >= 2:
            sil_score = silhouette_score(X_subset[mask], labels[mask])
            db_index = davies_bouldin_score(X_subset[mask], labels[mask])
        else:
            sil_score = None
            db_index = None
    else:
        sil_score = None
        db_index = None

    # -----------------------------
    # PRINT RESULTS
    # -----------------------------
    print(f"Clusters found: {n_clusters}")
    print(f"Noise points: {n_noise}")
    print(f"Silhouette Score: {sil_score}")
    print(f"Davies-Bouldin Index: {db_index}")

    # -----------------------------
    # SCATTER PLOT OF CLUSTERS
    # -----------------------------
    plt.figure(figsize=(6,5))

    # Use discrete colormap for clusters
    n_clusters_actual = n_clusters if n_clusters > 0 else 1
    colors = cm.get_cmap('tab10', n_clusters_actual)

    for label in unique_labels:
        if label == -1:
            plt.scatter(
                X_subset[labels == -1, 0],
                X_subset[labels == -1, 1],
                c='black',
                marker='x',
                s=50,
                label='Noise'
            )
        else:
            plt.scatter(
                X_subset[labels == label, 0],
                X_subset[labels == label, 1],
                c=[colors(label)],
                s=80,
                marker='o',
                edgecolor='k',
                label=f'Cluster {label}'
            )

    plt.xlabel(f"PC{pc1}")
    plt.ylabel(f"PC{pc2}")
    plt.title(f"DBSCAN Clusters: PC{pc1} vs PC{pc2}\nClusters={n_clusters}, Noise={n_noise}")
    plt.legend()
    plt.grid(True)
    plt.show()
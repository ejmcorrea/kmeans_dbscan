
# =====================================================
# IMPORT LIBRARIES
# =====================================================
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.spatial.distance import pdist

# =====================================================
# LOAD DATA
# =====================================================
df = pd.read_csv("FamilyIncomeAndExpenditure.csv")

# =====================================================
# PREPROCESSING
# =====================================================
num_cols = df.select_dtypes(include=['int64','float64']).columns

# Fill missing values
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# =====================================================
# SCALING
# =====================================================
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df[num_cols])

# =====================================================
# PCA (10 components for DBSCAN)
# =====================================================
pca = PCA(n_components=10)
X_pca = pca.fit_transform(df_scaled)

print("Number of PCs used:", X_pca.shape[1])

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
# RUN DBSCAN FOR EACH PAIR
# =====================================================
for pc1, pc2 in pc_pairs:

    idx1 = pc1 - 1
    idx2 = pc2 - 1

    if idx1 >= X_pca.shape[1] or idx2 >= X_pca.shape[1]:
        print(f"\nSkipping PC{pc1} & PC{pc2} (not available)")
        continue

    X_subset = X_pca[:, [idx1, idx2]]

    # -------------------------------------------------
    # Adaptive eps calculation
    # -------------------------------------------------
    distances = pdist(X_subset)
    mean_distance = distances.mean()
    eps = mean_distance * 0.6

    # -------------------------------------------------
    # DBSCAN
    # -------------------------------------------------
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_subset)

    unique_labels = set(labels)
    n_clusters = len(unique_labels - {-1})
    n_noise = list(labels).count(-1)

    # -------------------------------------------------
    # Evaluation Metrics
    # -------------------------------------------------
    sil_score = "N/A"
    db_index = "N/A"

    if n_clusters >= 2:
        mask = labels != -1  # remove noise
        
        if mask.sum() > 1 and len(set(labels[mask])) >= 2:
            sil_score = round(
                silhouette_score(X_subset[mask], labels[mask]), 4
            )
            db_index = round(
                davies_bouldin_score(X_subset[mask], labels[mask]), 4
            )

    # =====================================================
    # PRINT RESULTS
    # =====================================================
    print("\n----------------------------------------")
    print(f"PC{pc1} vs PC{pc2}")
    print(f"eps used: {eps:.4f}")
    print(f"Clusters found: {n_clusters}")
    print(f"Noise points: {n_noise}")
    print(f"Silhouette Score: {sil_score}")
    print(f"Davies-Bouldin Index: {db_index}")
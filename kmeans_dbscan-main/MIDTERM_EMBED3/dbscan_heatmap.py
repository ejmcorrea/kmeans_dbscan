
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
from scipy.spatial.distance import pdist, squareform

# =====================================================
# LOAD DATA
# =====================================================
df = pd.read_csv("FamilyIncomeAndExpenditure.csv")  # Change path if needed

# =====================================================
# PREPROCESSING
# =====================================================
num_cols = df.select_dtypes(include=['int64','float64']).columns

# Fill missing values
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

print("Number of PCs used:", X_pca.shape[1])

# =====================================================
# DBSCAN ON PC1 vs PC2
# =====================================================
X_pc12 = X_pca[:, [0, 1]]  # PC1 and PC2

# Adaptive eps
distances = pdist(X_pc12)
mean_distance = distances.mean()
eps = mean_distance * 0.6
min_samples = 5

db = DBSCAN(eps=eps, min_samples=min_samples)
labels = db.fit_predict(X_pc12)

# Count clusters and noise
unique_labels = set(labels)
n_clusters = len(unique_labels - {-1})
n_noise = list(labels).count(-1)

# Evaluation metrics (exclude noise)
if n_clusters >= 2:
    mask = labels != -1
    if mask.sum() > 1 and len(set(labels[mask])) >= 2:
        sil_score = silhouette_score(X_pc12[mask], labels[mask])
        db_index = davies_bouldin_score(X_pc12[mask], labels[mask])
    else:
        sil_score = None
        db_index = None
else:
    sil_score = None
    db_index = None

print("\nDBSCAN (PC1 vs PC2)")
print(f"Clusters found: {n_clusters}")
print(f"Noise points: {n_noise}")
print(f"Silhouette Score: {sil_score}")
print(f"Davies-Bouldin Index: {db_index}")

# =====================================================
# HEATMAP OF CLUSTER CENTERS (mean of PC1 & PC2 per cluster)
# =====================================================
cluster_means = []
cluster_labels = [l for l in unique_labels if l != -1]

for cl in cluster_labels:
    cluster_means.append(X_pc12[labels == cl].mean(axis=0))

cluster_df = pd.DataFrame(cluster_means, columns=['PC1','PC2'])

plt.figure(figsize=(6,5))
plt.imshow(cluster_df, cmap='coolwarm', aspect='auto')
plt.colorbar(label="PC Value")
plt.xticks(range(cluster_df.shape[1]), cluster_df.columns)
plt.yticks(range(cluster_df.shape[0]), [f'Cluster {i}' for i in cluster_labels])
plt.title("DBSCAN Cluster Centers Heatmap (PC1 vs PC2)")
plt.show()

# =====================================================
# IMPORT LIBRARIES
# =====================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

# =====================================================
# LOAD DATA
# =====================================================
df = pd.read_csv("FamilyIncomeAndExpenditure.csv")  # CHANGE PATH

# =====================================================
# PREPROCESSING
# =====================================================
num_cols = df.select_dtypes(include=['int64','float64']).columns

# Fill missing values
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# IQR clipping (optional for KMeans)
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
df_scaled = scaler.fit_transform(df[num_cols])

# =====================================================
# PCA
# =====================================================
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(df_scaled)

print("Number of PCs retained:", X_pca.shape[1])

# =====================================================
# K-MEANS ON PC1 vs PC2
# =====================================================
X_pc12 = X_pca[:, [0, 1]]  # PC1 & PC2

k = 3  # choose k
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_pc12)
centroids = kmeans.cluster_centers_

# =====================================================
# EVALUATION METRICS
# =====================================================
sil_score = silhouette_score(X_pc12, labels)
db_index = davies_bouldin_score(X_pc12, labels)

print(f"\nK-Means (PC1 vs PC2, k={k})")
print(f"Silhouette Score: {sil_score:.4f}")
print(f"Davies-Bouldin Index: {db_index:.4f}")

# =====================================================
# HEATMAP OF CLUSTER CENTERS
# =====================================================
cluster_df = pd.DataFrame(
    centroids,
    columns=['PC1','PC2']
)
plt.figure(figsize=(6,5))
sns.heatmap(cluster_df, annot=True, cmap='coolwarm', cbar=True)
plt.title(f"K-Means Cluster Centers Heatmap (PC1 vs PC2, k={k})")
plt.xlabel("Principal Component")
plt.ylabel("Cluster")
plt.show()
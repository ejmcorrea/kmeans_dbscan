
# =====================================================
# IMPORT LIBRARIES
# =====================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

# =====================================================
# LOAD DATA
# =====================================================
df = pd.read_csv("FamilyIncomeAndExpenditure.csv")  # change path if needed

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

print("Number of PCs retained:", X_pca.shape[1])

# =====================================================
# K-DISTANCE PLOT (for DBSCAN)
# =====================================================
X_pc12 = X_pca[:, [0, 1]]  # PC1 vs PC2
min_samples = 5  # same as DBSCAN min_samples

# Compute k-nearest neighbors
nbrs = NearestNeighbors(n_neighbors=min_samples).fit(X_pc12)
distances, indices = nbrs.kneighbors(X_pc12)

# Take the k-th nearest neighbor distance for each point
k_distances = np.sort(distances[:, min_samples - 1])

# Plot k-distance graph
plt.figure(figsize=(7,5))
plt.plot(k_distances)
plt.xlabel("Points sorted by distance")
plt.ylabel(f"{min_samples}-distance")
plt.title(f"DBSCAN k-distance plot (PC1 vs PC2, k={min_samples})")
plt.grid(True)
plt.show()

# Print suggested eps
# A simple heuristic: use the distance at the point where the curve sharply bends
# For simplicity, here we can just print the max distance as a rough estimate
suggested_eps = k_distances[int(0.9 * len(k_distances))]  # distance at 90th percentile
print(f"Suggested eps (90th percentile k-distance): {suggested_eps:.4f}")
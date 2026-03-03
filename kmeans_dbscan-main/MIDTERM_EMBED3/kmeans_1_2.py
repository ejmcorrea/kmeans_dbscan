# -------------------------------------------------
# K-MEANS CLUSTERING WITH FULL PREPROCESSING + PCA
# -------------------------------------------------

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Turn on interactive plotting (so multiple plots show properly)
plt.ion()

# -------------------------------------------------
# 1️⃣ LOAD DATA
# -------------------------------------------------
df = pd.read_csv("FamilyIncomeAndExpenditure.csv")  # 🔁 change to your file name

# -------------------------------------------------
# 2️⃣ HANDLE MISSING VALUES
# -------------------------------------------------
num_cols = df.select_dtypes(include=['int64','float64']).columns
cat_cols = df.select_dtypes(include=['object','category']).columns

# Impute numerical columns with median
for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

# Impute categorical columns with mode
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# -------------------------------------------------
# 3️⃣ HANDLE OUTLIERS USING IQR (CLIPPING)
# -------------------------------------------------
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df[col] = df[col].clip(lower_bound, upper_bound)

# -------------------------------------------------
# 4️⃣ SCALE NUMERICAL FEATURES
# -------------------------------------------------
scaler = StandardScaler()
df_scaled = df.copy()
df_scaled[num_cols] = scaler.fit_transform(df[num_cols])

# -------------------------------------------------
# 5️⃣ PCA (RETAIN 95% VARIANCE)
# -------------------------------------------------
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(df_scaled[num_cols])

print("Number of principal components selected:", X_pca.shape[1])

# Optional: select first 26 PCs
X_pca2 = X_pca[:, :26]

# -------------------------------------------------
# 6️⃣ SELECT PC1 & PC2 FOR CLUSTERING
# -------------------------------------------------
X_kmeans = X_pca2[:, [0, 1]]

# -------------------------------------------------
# 7️⃣ ELBOW METHOD
# -------------------------------------------------
inertia_values = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_kmeans)
    inertia_values.append(kmeans.inertia_)

plt.figure(figsize=(6,4))
plt.plot(K_range, inertia_values, marker='o')
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

# -------------------------------------------------
# 8️⃣ SILHOUETTE SCORES
# -------------------------------------------------
print("\nSilhouette Scores:")

best_score = -1
best_k = 2

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_kmeans)
    score = silhouette_score(X_kmeans, labels)
    print(f"k = {k}, Silhouette Score = {score:.3f}")
    
    if score > best_score:
        best_score = score
        best_k = k

print(f"\nBest k based on Silhouette Score: {best_k}")

# -------------------------------------------------
# 9️⃣ FINAL K-MEANS WITH BEST k
# -------------------------------------------------
kmeans_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
labels_final = kmeans_final.fit_predict(X_kmeans)
centroids = kmeans_final.cluster_centers_

# -------------------------------------------------
# 🔟 FINAL CLUSTER PLOT
# -------------------------------------------------
plt.figure(figsize=(8,5))

plt.scatter(X_kmeans[:, 0], X_kmeans[:, 1], 
            c=labels_final, cmap='tab10', s=50)

plt.scatter(centroids[:, 0], centroids[:, 1], 
            c='red', marker='X', s=200, label='Centroids')

plt.xlabel("PC1 (Income & Major Expenses)")
plt.ylabel("PC2 (Family Size & Staple Consumption)")
plt.title(f"K-Means Clustering (k={best_k})")
plt.legend()
plt.show()

# Keep last plot open
plt.ioff()
plt.show()
# ----------------------------
# DBSCAN on Family Income/Expenditure Data (PC1 vs PC2)
# VS Code Ready
# ----------------------------

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

# ----------------------------
# 1️⃣ Load your dataset
# Make sure your CSV file is in the same folder or provide full path
# ----------------------------
df = pd.read_csv("FamilyIncomeAndExpenditure.csv")  # replace with your CSV file name

# ----------------------------
# 2️⃣ Handle missing values
# ----------------------------
num_cols = df.select_dtypes(include=['int64','float64']).columns
cat_cols = df.select_dtypes(include=['object','category']).columns

# Fill numerical columns with median
for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

# Fill categorical columns with mode
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# ----------------------------
# 3️⃣ Handle outliers (optional)
# ----------------------------
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df[col] = df[col].clip(lower_bound, upper_bound)

# ----------------------------
# 4️⃣ Scale numerical columns
# ----------------------------
scaler = StandardScaler()
df_scaled = df.copy()
df_scaled[num_cols] = scaler.fit_transform(df[num_cols])

# ----------------------------
# 5️⃣ PCA for dimensionality reduction
# ----------------------------
pca = PCA(n_components=0.95)  # retain 95% variance
X_pca = pca.fit_transform(df_scaled[num_cols])

# Optionally select first 26 PCs
X_pca2 = X_pca[:, :26]

# ----------------------------
# 6️⃣ Select PCs for DBSCAN clustering (PC1 vs PC2)
# ----------------------------
# PC1 = column 0, PC2 = column 1
X_dbscan = X_pca2[:, [0, 1]]

# ----------------------------
# 7️⃣ Scale for DBSCAN
# ----------------------------
scaler_db = StandardScaler()
X_dbscan_scaled = scaler_db.fit_transform(X_dbscan)

# ----------------------------
# 8️⃣ DBSCAN parameters
# ----------------------------
eps_values = [0.5, 1.0, 1.5, 2.0]  # adjust if needed
min_samples = 5
sil_scores = []

# ----------------------------
# 9️⃣ Run DBSCAN for each eps
# ----------------------------
for eps in eps_values:
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_dbscan_scaled)
    
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    
    # Silhouette score (if more than 1 cluster)
    if n_clusters > 1:
        score = silhouette_score(X_dbscan_scaled, labels)
        sil_scores.append(score)
        print(f"eps={eps} -> {n_clusters} clusters -> Silhouette Score: {score:.3f}")
    else:
        sil_scores.append(np.nan)
        print(f"eps={eps} -> {n_clusters} clusters -> Silhouette Score: cannot compute")
    
    # ----------------------------
    # Plot clusters
    # ----------------------------
    core_samples_mask = np.zeros_like(labels, dtype=bool)
    core_samples_mask[db.core_sample_indices_] = True
    
    plt.figure(figsize=(8,5))
    unique_labels = set(labels)
    
    for k in unique_labels:
        if k == -1:
            col = 'black'
            marker = 'x'
            label_name = 'Noise'
        else:
            col = plt.cm.tab10(k % 10)
            marker = 'o'
            label_name = f'Cluster {k}'
        
        # Core points
        plt.scatter(X_dbscan_scaled[(labels == k) & core_samples_mask, 0],
                    X_dbscan_scaled[(labels == k) & core_samples_mask, 1],
                    c=[col], marker=marker, s=80, label=f'{label_name} (core)')
        
        # Border points
        plt.scatter(X_dbscan_scaled[(labels == k) & ~core_samples_mask, 0],
                    X_dbscan_scaled[(labels == k) & ~core_samples_mask, 1],
                    c=[col], marker=marker, s=40, alpha=0.5, label=f'{label_name} (border)')
    
    plt.xlabel('PC1 (Income & Major Expenses)')
    plt.ylabel('PC2 (Family size & Staple consumption)')
    plt.title(f'DBSCAN Clusters on PC1 vs PC2 (eps={eps})')
    plt.legend(loc='best', fontsize=8)
    plt.show()

# ----------------------------
# 10️⃣ Optional: plot silhouette score vs eps
# ----------------------------
plt.figure(figsize=(6,4))
plt.plot(eps_values, sil_scores, marker='o')
plt.xlabel('eps')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Score vs eps (DBSCAN on PC1 vs PC2)')
plt.show()
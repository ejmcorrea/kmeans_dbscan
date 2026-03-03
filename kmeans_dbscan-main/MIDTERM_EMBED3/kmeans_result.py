# =====================================================
# IMPORT LIBRARIES
# =====================================================
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from itertools import combinations

# =====================================================
# LOAD DATA
# =====================================================
df = pd.read_csv("FamilyIncomeAndExpenditure.csv")  # CHANGE THIS IF NEEDED

# =====================================================
# PREPROCESSING
# =====================================================
num_cols = df.select_dtypes(include=['int64','float64']).columns
cat_cols = df.select_dtypes(include=['object','category']).columns

# Fill missing values
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Handle outliers (IQR clipping)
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
# PCA (95% Variance Retained)
# =====================================================
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(df_scaled[num_cols])

print("Number of PCs retained:", X_pca.shape[1])

# =====================================================
# TEST PC1–PC5 WITH k=2–4
# =====================================================
results = []

pc_indices = range(min(5, X_pca.shape[1]))  # PC1–PC5
pc_pairs = list(combinations(pc_indices, 2))

for pc1, pc2 in pc_pairs:
    X_subset = X_pca[:, [pc1, pc2]]
    
    for k in range(2, 5):   # k = 2 to 4
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_subset)
        
        # Evaluation Metrics
        sil_score = silhouette_score(X_subset, labels)
        db_score = davies_bouldin_score(X_subset, labels)
        inertia = kmeans.inertia_
        
        # PRINT PER MODEL (NEW)
        print(f"PC{pc1+1} vs PC{pc2+1} | k={k}")
        print(f"   Silhouette Score     : {sil_score:.4f}")
        print(f"   Davies-Bouldin Index : {db_score:.4f}")
        print(f"   Inertia              : {inertia:.4f}")
        print("-" * 50)

        results.append({
            "PC1": pc1 + 1,
            "PC2": pc2 + 1,
            "k": k,
            "Silhouette Score": sil_score,
            "Davies-Bouldin Index": db_score,
            "Inertia": inertia
        })

# =====================================================
# RESULTS DATAFRAME
# =====================================================
results_df = pd.DataFrame(results)

# Sort by Silhouette Score (Higher is better)
results_sorted_sil = results_df.sort_values(
    by="Silhouette Score",
    ascending=False
).reset_index(drop=True)

# Sort by Inertia (Lower is better)
results_sorted_inertia = results_df.sort_values(
    by="Inertia",
    ascending=True
).reset_index(drop=True)

print("\n==============================")
print("TOP 5 BEST MODELS (BY SILHOUETTE)")
print("==============================")
print(results_sorted_sil.head(5))

print("\n==============================")
print("TOP 5 LOWEST INERTIA MODELS")
print("==============================")
print(results_sorted_inertia.head(5))

print("\n==============================")
print("WORST MODEL (LOWEST SILHOUETTE)")
print("==============================")
print(results_sorted_sil.tail(1))
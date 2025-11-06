# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load Dataset
df = pd.read_csv("Iris.csv")
df.head()

# Drop unnecessary columns
# "Id" column is not useful for clustering
df = df.drop("Id", axis=1)

# Features only (drop target "Species" for unsupervised clustering)
X = df.drop("Species", axis=1)

# Standardize features 
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method to find optimal number of clusters
inertia = []  # Sum of squared distances to closest cluster center

K_range = range(1, 11)  
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

# Plot Elbow curve
plt.figure(figsize=(6, 4))
plt.plot(K_range, inertia, 'bo-')
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia (Within-Cluster SSE)")
plt.title("Elbow Method for Optimal k")
plt.show()

# Apply KMeans with optimal clusters (from elbow method, usually k=3 for Iris)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

df.head()

# Visualize Clusters
plt.figure(figsize=(6,4))
sns.scatterplot(x=df['SepalLengthCm'], y=df['SepalWidthCm'],
                hue=df['Cluster'], palette="viridis", s=100)
plt.title("K-Means Clustering (Sepal Features)")
plt.show()

plt.figure(figsize=(6,4))
sns.scatterplot(x=df['PetalLengthCm'], y=df['PetalWidthCm'],
                hue=df['Cluster'], palette="viridis", s=100)
plt.title("K-Means Clustering (Petal Features)")
plt.show()

# Compare with Actual Species
print("Cluster vs Actual Species Crosstab:")
print(pd.crosstab(df['Cluster'], df['Species']))


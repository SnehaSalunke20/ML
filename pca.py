import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

import pandas as pd

# Load your dataset
data = pd.read_csv("Wine.csv")

print("First 5 rows of the dataset:")
print(data.head())  

# Features = all columns except 'Customer_Segment'
X = data.drop('Customer_Segment', axis=1)

# Target = Customer Segment (e.g., 1, 2, 3 — you can treat as wine classes)
y = data['Customer_Segment']

# Features = all columns except 'Customer_Segment'
X = data.drop('Customer_Segment', axis=1)

# Target = Customer Segment (e.g., 1, 2, 3 — you can treat as wine classes)
y = data['Customer_Segment']

print(f"\nShape of the feature data (X): {X.shape}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

import matplotlib.pyplot as plt

plt.figure(figsize=(6, 4))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', edgecolor='k', s=40)
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('PCA - Wine Dataset by Customer Segment')
plt.colorbar(scatter, label='Customer Segment')
plt.grid(True)
plt.show()

print("Explained Variance Ratio:", pca.explained_variance_ratio_)
print("Total Variance Captured (2 components):", sum(pca.explained_variance_ratio_))


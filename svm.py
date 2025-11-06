# Import Libraries
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load Dataset
digits = datasets.load_digits()

print("Dataset shape:", digits.data.shape)
print(digits.data[0])
print("Number of classes:", len(digits.target_names))

# Display a few sample images
fig, axes = plt.subplots(1, 5, figsize=(10, 3))
for i, ax in enumerate(axes):
    ax.imshow(digits.images[i], cmap='gray')
    ax.set_title(f"Label: {digits.target[i]}")
    ax.axis('off')
plt.show()


# Prepare Data
X = digits.data      # Flattened pixel features
y = digits.target    # Labels (0–9)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train SVM Model (Linear Kernel)
svm_linear = SVC(kernel='linear', C=1.0)
svm_linear.fit(X_train, y_train)

y_pred_linear = svm_linear.predict(X_test)

# Evaluate Linear SVM
print("Accuracy (Linear SVM):", accuracy_score(y_test, y_pred_linear))
print("\nClassification Report:\n", classification_report(y_test, y_pred_linear))

cm = confusion_matrix(y_test, y_pred_linear)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d", xticklabels=digits.target_names, yticklabels=digits.target_names)
plt.title("Confusion Matrix - Linear SVM")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Train SVM Model (RBF Kernel)
svm_rbf = SVC(kernel='rbf', gamma='scale', C=10)   # hyperparameters tuned for digits dataset
svm_rbf.fit(X_train, y_train)

y_pred_rbf = svm_rbf.predict(X_test)

# Evaluate RBF SVM
print("Accuracy (RBF SVM):", accuracy_score(y_test, y_pred_rbf))
print("\nClassification Report:\n", classification_report(y_test, y_pred_rbf))

cm = confusion_matrix(y_test, y_pred_rbf)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, cmap="Greens", fmt="d", xticklabels=digits.target_names, yticklabels=digits.target_names)
plt.title("Confusion Matrix - RBF SVM")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


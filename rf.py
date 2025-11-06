import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

cols = ['buying', 'maint', 'doors', 'people', 'lug_boot', 'safety', 'class']
data = pd.read_csv("car_evaluation.csv", names=cols, header=None)
data.head()

encoder = LabelEncoder()
for col in data.columns:
    data[col] = encoder.fit_transform(data[col])
data.head()

data['class'].value_counts()

X = data.drop('class', axis=1)
y = data['class']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
class_report = classification_report(y_test, y_pred)
print("Accuracy:", acc)
print("\nClassification Report:\n", class_report)

imp = pd.Series(rf.feature_importances_, index=X.columns)
imp.sort_values().plot(kind='barh', figsize=(6,4))
plt.title("Feature Importance in Car Safety Prediction")
plt.show()
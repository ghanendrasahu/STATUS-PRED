import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load the data
df = pd.read_csv("comprehensive_data.csv")

# 2. Setup Features and Target
features = ['age', 'sex', 'marital', 'emp', 'health_c', 'EDATTAIN', 'edyrs', 'v155', 'hitotal']
X = df[features]
y = df['hv270']

# 3. Split into Train/Test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train the AI
print("Training the Status Prediction Model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Define y_pred (This fixes your error!)
y_pred = model.predict(X_test)

# 6. Accuracy and Report
accuracy = accuracy_score(y_test, y_pred)
print(f"\nMODEL ACCURACY: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 7. Chart: Feature Importance
importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(x=importances, y=importances.index, hue=importances.index, palette='magma', legend=False)
plt.title("Key Predictors of Social Status")
plt.xlabel("Importance Score")
plt.savefig("feature_importance.png")

# 8. Chart: Confusion Matrix (This fixes your error!)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=[1,2,3,4,5], yticklabels=[1,2,3,4,5])
plt.title('Where is the AI getting confused?')
plt.xlabel('Predicted Status')
plt.ylabel('Actual Status')
plt.savefig('confusion_matrix.png')

# 9. Test Prediction for a new person
sample_df = pd.DataFrame([[35, 1, 1, 1, 2, 3, 16, 1, 95000]], columns=features)
test_pred = model.predict(sample_df)
print(f"\nTest Prediction for 35yr old, $95k Income: Quintile {test_pred[0]}")
print("\nSuccess! Two charts saved: 'feature_importance.png' and 'confusion_matrix.png'")
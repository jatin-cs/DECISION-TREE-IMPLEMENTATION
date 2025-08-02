import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv('heart.csv')
df.head()

df.info()
df.describe()
df.isnull().sum()

# Check target distribution
sns.countplot(x='target', data=df)
plt.title("Target Class Distribution")
plt.show()

plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation")
plt.show()

X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

plt.figure(figsize=(20, 10))
plot_tree(model, feature_names=X.columns, class_names=["No Disease", "Disease"], filled=True)
plt.title("Decision Tree for Heart Disease Prediction")
plt.show()

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

importances = model.feature_importances_
features = X.columns
importance_df = pd.DataFrame({'Feature': features, 'Importance': importances})
importance_df = importance_df.sort_values(by='Importance', ascending=False)

# Plot
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=importance_df)
plt.title("Feature Importance in Decision Tree")
plt.show()

# TASK 2: MODEL VISUALIZATION

pip install graphviz

from sklearn.tree import export_graphviz
import graphviz

# Export as DOT format
dot_data = export_graphviz(
    model,
    out_file=None,
    feature_names=X.columns,
    class_names=["No Disease", "Disease"],
    filled=True,
    rounded=True,
    special_characters=True
)

# Visualize using Graphviz
graph = graphviz.Source(dot_data)
graph.render("decision_tree")  # saves as PDF
graph  # displays in notebook

from mlxtend.plotting import plot_decision_regions
import numpy as np

# Select only 2 features for 2D plotting
X_selected = X[['cp', 'thal']].copy()  # or choose other 2 important features
X_selected = X_selected.values

# Fit model on reduced data
model_2d = DecisionTreeClassifier(max_depth=3).fit(X_selected, y)

# Plot decision regions
plt.figure(figsize=(8, 6))
plot_decision_regions(X_selected, y.values, clf=model_2d, legend=2)
plt.xlabel("cp")
plt.ylabel("thal")
plt.title("Decision Boundaries (Tree with cp vs thal)")
plt.show()

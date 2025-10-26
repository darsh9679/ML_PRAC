# Classification and regression tree
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# -------- Fruit dataset --------
X = np.array([[1,3],[2,5],[3,7],[1,2],[2,6],[3,8]])
y = np.array(['Apple','Banana','Mango','Apple','Banana','Mango'])

# -------- Train Decision Tree --------
clf = DecisionTreeClassifier(criterion="gini")
clf.fit(X, y)

# -------- User Input for Prediction --------
f1 = float(input("Enter feature 1 (color code 1=red,2=yellow,3=green): "))
f2 = float(input("Enter feature 2 (size): "))
pred = clf.predict([[f1, f2]])[0]
print(f"\nPredicted Fruit: {pred}")

# -------- Plot Decision Tree --------
plt.figure(figsize=(10,6))
plot_tree(clf,
          feature_names=['Color Code','Size'],
          class_names=np.unique(y),
          filled=True,
          rounded=True)
plt.title("Decision Tree for Fruit Classification")
plt.show()

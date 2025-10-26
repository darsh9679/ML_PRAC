# bagging boosting (Ensemble Learning)
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier

# -------- Dataset --------
X = np.array([[1,2],[2,3],[3,4],[4,5],[5,6]])
y = np.array([0,0,0,1,1])

# -------- Model choice --------
choice = input("Choose model (bagging/boosting): ").strip().lower()
model = BaggingClassifier().fit(X, y) if choice=="bagging" else AdaBoostClassifier().fit(X, y)

# -------- User input --------
f1 = float(input("Enter feature 1: "))
f2 = float(input("Enter feature 2: "))
pred = model.predict([[f1, f2]])[0]
print(f"\nPredicted Class: {pred}")

# -------- 2D Plot --------
plt.scatter(X[:,0], X[:,1], c=model.predict(X), label='Train')
plt.scatter(f1, f2, c='yellow', edgecolors='black', s=150, label='User Input')
plt.title(f"{choice.capitalize()}")
plt.legend(); plt.show()

# -------- Confusion Matrix --------
y_pred = model.predict(X)
cm = np.array([[np.sum((y==0)&(y_pred==0)), np.sum((y==0)&(y_pred==1))],
               [np.sum((y==1)&(y_pred==0)), np.sum((y==1)&(y_pred==1))]])
plt.imshow(cm, interpolation='nearest', cmap='Blues')
plt.title("Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("Actual")
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i,j]), ha="center", va="center")
plt.xticks([0,1]); plt.yticks([0,1]); plt.colorbar(); plt.show()

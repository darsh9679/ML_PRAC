import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

# --- Dataset ---
X = np.array([[85,78,92,70,95],[45,56,48,60,65],[75,85,80,72,90],
              [50,52,46,55,60],[95,92,96,85,98],[65,60,70,68,80],
              [82,88,85,75,93],[40,45,42,50,55],[72,70,78,65,85],
              [90,86,88,80,97]])
y = np.array([1,0,1,0,1,1,1,0,1,1])
students = [f"S{i}" for i in range(1,11)]

# --- Standardize & PCA ---
X_scaled = StandardScaler().fit_transform(X)
X_pca = PCA(n_components=2).fit_transform(X_scaled)
print("Transformed Data (2D PCA, first 5 rows):\n", np.round(X_pca[:5],2))

# --- Scatter plot ---
plt.figure(figsize=(7,5))
for label, color in zip([0,1], ['red','green']):
    plt.scatter(X_pca[y==label,0], X_pca[y==label,1],
                label=("Fail" if label==0 else "Pass"), c=color, s=80, edgecolor='k')
plt.xlabel("Academic Performance"); plt.ylabel("Attendance")
plt.title("PCA of Student Dataset"); plt.legend(); plt.show()

# --- Confusion Matrix (visual) ---
y_pred = y  # perfect prediction
cm = confusion_matrix(y, y_pred)
cm_norm = cm.astype(float)/cm.sum()
plt.imshow(cm_norm, cmap='Blues', interpolation='nearest')
plt.title("Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("Actual")
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j,i,f"{cm_norm[i,j]:.2f}",ha="center",va="center")
plt.colorbar(); plt.show()

# --- Terminal Results ---
print("\n=== Student Results ===")
for s,l in zip(students,y): print(f"{s}: {'Pass' if l else 'Fail'}")

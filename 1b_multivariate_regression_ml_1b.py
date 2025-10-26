# Multivariate Regression
import numpy as np, matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

X_m = np.array([[1,2],[2,3],[3,4],[4,5],[5,6]])
y_m = np.array([3,5,7,9,11])

theta = np.linalg.pinv(np.c_[np.ones(X_m.shape[0]), X_m]) @ y_m
X1, X2 = np.meshgrid(np.linspace(1,6,10), np.linspace(2,7,10))
Y = theta[0] + theta[1]*X1 + theta[2]*X2

# get user input (two numbers: x1 x2)
x1_str, x2_str = input("Enter x1 and x2 separated by space: ").split()
x1, x2 = float(x1_str), float(x2_str)
y_pred_point = theta[0] + theta[1]*x1 + theta[2]*x2
print(f"Predicted y = {y_pred_point:.3f}")

# 3D plot with predicted point
fig = plt.figure(figsize=(6,4))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(X1, X2, Y, alpha=0.6, color='r')
ax.scatter(X_m[:,0], X_m[:,1], y_m, s=40)
ax.scatter([x1], [x2], [y_pred_point], s=100, marker='X')   # predicted point
ax.text(x1, x2, y_pred_point, f"  {y_pred_point:.2f}")
ax.set_xlabel('X1'); ax.set_ylabel('X2'); ax.set_zlabel('y')
plt.title("Multivariate Regression 3D")
plt.tight_layout()
plt.show()

# predictions and binary labels (threshold = mean)
y_pred = theta[0] + theta[1]*X_m[:,0] + theta[2]*X_m[:,1]
thr = y_m.mean()
y_true_bin = (y_m > thr).astype(int)
y_pred_bin = (y_pred > thr).astype(int)

# confusion matrix (manual)
cm = np.array([[np.sum((y_true_bin==0)&(y_pred_bin==0)), np.sum((y_true_bin==0)&(y_pred_bin==1))],
               [np.sum((y_true_bin==1)&(y_pred_bin==0)), np.sum((y_true_bin==1)&(y_pred_bin==1))]])

# plot confusion matrix
plt.figure(figsize=(4,4))
plt.imshow(cm, interpolation='nearest')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i,j]), ha="center", va="center")
plt.xticks([0,1]); plt.yticks([0,1])
plt.colorbar()
plt.show()

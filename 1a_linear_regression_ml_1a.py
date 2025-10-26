# Linear Regression (input -> predict -> plot) + confusion matrix (unchanged)
import numpy as np
import matplotlib.pyplot as plt

# data
X = np.array([1,2,3,4,5])
y = np.array([2,4,6,8,10])

# closed-form linear regression
m = (np.mean(X*y) - np.mean(X)*np.mean(y)) / (np.mean(X*X) - np.mean(X)**2)
c = np.mean(y) - m*np.mean(X)
y_pred = m*X + c

# get user input and predict
x = float(input("Enter x to predict y: ").strip())
y_pred_point = m*x + c
print(f"Predicted y = {y_pred_point:.3f}")

# plot regression and predicted point
plt.figure()
plt.scatter(X, y)
plt.plot(X, y_pred)
plt.scatter([x], [y_pred_point], s=100, marker='X')   # predicted point
plt.text(x, y_pred_point, f"  {y_pred_point:.2f}")
plt.title("Linear Regression")
plt.xlabel("X"); plt.ylabel("y")
plt.show()

# create binary labels and predictions
y_true_bin = (y > 5).astype(int)
y_pred_bin = (y_pred > 5).astype(int)

# confusion matrix (manual)
cm = np.array([[np.sum((y_true_bin==0)&(y_pred_bin==0)), np.sum((y_true_bin==0)&(y_pred_bin==1))],
               [np.sum((y_true_bin==1)&(y_pred_bin==0)), np.sum((y_true_bin==1)&(y_pred_bin==1))]])

# plot confusion matrix
plt.figure()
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

# print slope and intercept
print(f"m = {m:.2f}, c = {c:.2f}")

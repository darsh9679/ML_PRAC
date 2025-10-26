# Logistic (input -> predict -> plot) + confusion matrix (unchanged)
import numpy as np
import matplotlib.pyplot as plt

def sigmoid(z): return 1/(1+np.exp(-z))
Xl = np.array([1,2,3,4,5]); yl = np.array([0,0,0,1,1])
w0, w1 = -7, 2
Xr = np.linspace(0,6,200); Yp = sigmoid(w0 + w1*Xr)

# user input -> predict
x = float(input("Enter x to predict probability: ").strip())
prob = sigmoid(w0 + w1*x)
pred_class = int(prob > 0.5)
print(f"Predicted probability = {prob:.3f}, class = {pred_class}")

# plot
plt.figure()
plt.scatter(Xl, yl)
plt.plot(Xr, Yp, 'r')
plt.scatter([x], [prob], s=100, marker='X')
plt.text(x, prob, f"  {prob:.2f}")
plt.title("Logistic Regression")
plt.ylim(-0.1,1.1)
plt.show()

# confusion matrix (manual)
y_pred_probs = sigmoid(w0 + w1*Xl)
y_true_bin = yl
y_pred_bin = (y_pred_probs > 0.5).astype(int)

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

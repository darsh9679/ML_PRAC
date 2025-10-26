# SVM
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ------------------ SVM Class ------------------
class SVM:
    def __init__(self, lr=0.001, lmbd=0.01, n_iters=1000):
        self.lr, self.lmbd, self.n_iters = lr, lmbd, n_iters
        self.w, self.b = None, None

    def fit(self, X, y):
        y_ = np.where(y <= 0, -1, 1)
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features); self.b = 0
        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                cond = y_[idx] * (np.dot(x_i, self.w) + self.b) >= 1
                dw = self.lmbd*self.w if cond else self.lmbd*self.w - y_[idx]*x_i
                db = 0 if cond else -y_[idx]
                self.w -= self.lr*dw; self.b -= self.lr*db

    def predict(self, X):
        pred = np.sign(np.dot(X, self.w) + self.b)
        pred[pred == 0] = 1
        return pred

    def decision_function(self, X):
        return np.dot(X, self.w) + self.b

# ------------------ Metrics ------------------
def metrics(y_true, y_pred):
    tp = np.sum((y_true==1)&(y_pred==1)); tn = np.sum((y_true==-1)&(y_pred==-1))
    fp = np.sum((y_true==-1)&(y_pred==1)); fn = np.sum((y_true==1)&(y_pred==-1))
    accuracy = (tp+tn)/len(y_true)
    precision = tp/(tp+fp) if (tp+fp)>0 else 0
    recall = tp/(tp+fn) if (tp+fn)>0 else 0
    f1 = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0
    cm = np.array([[tn, fp],[fn, tp]])
    return accuracy, precision, recall, f1, cm

def plot_cm(cm):
    plt.matshow(cm, cmap='Blues'); plt.colorbar()
    plt.title('Confusion Matrix'); plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.xticks([0,1], ['Pred -1','Pred 1']); plt.yticks([0,1], ['Actual -1','Actual 1'])
    for (i,j), val in np.ndenumerate(cm):
        plt.text(j,i,str(val),ha='center',va='center')
    plt.show()

# ------------------ Visualization ------------------
def visualize_svm(X, y, model, user_point=None, user_label=None):
    def hyperplane(x, w, b, offset):
        return (-w[0]*x + b + offset)/w[1]
    x_min, x_max = X[:,0].min(), X[:,0].max()
    plt.figure()
    plt.scatter(X[y==-1,0], X[y==-1,1], color='blue', label='Low Performer (-1)', edgecolors='k')
    plt.scatter(X[y==1,0], X[y==1,1], color='red', label='High Performer (1)', edgecolors='k')
    plt.plot([x_min,x_max],[hyperplane(x_min,model.w,model.b,0), hyperplane(x_max,model.w,model.b,0)], 'k-', label='Decision boundary')
    plt.plot([x_min,x_max],[hyperplane(x_min,model.w,model.b,-1), hyperplane(x_max,model.w,model.b,-1)], 'k--', label='Margin -1')
    plt.plot([x_min,x_max],[hyperplane(x_min,model.w,model.b,1), hyperplane(x_max,model.w,model.b,1)], 'k--', label='Margin +1')
    if user_point is not None:
        plt.scatter(user_point[0], user_point[1], color='green', s=100, edgecolors='black', marker='*', label=f'User Input: {user_label}')
    plt.xlabel("Study Hours (normalized)"); plt.ylabel("Marks (normalized)")
    plt.title("SVM Decision Boundary - Student Performance"); plt.legend(); plt.show()

# ------------------ Generate Dataset ------------------
np.random.seed(42); n=150
study_hours = np.random.normal(5,2,2*n)
y = np.array([-1]*n + [1]*n)
marks = np.zeros(2*n)
marks[:n] = 5*study_hours[:n]+20+np.random.normal(0,8,n)
marks[n:] = 7*study_hours[n:]+30+np.random.normal(0,8,n)
marks = np.clip(marks,0,100)
X = np.column_stack((study_hours, marks))
scaler = StandardScaler(); X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ------------------ Train SVM ------------------
svm = SVM(); svm.fit(X_train, y_train)
pred = svm.predict(X_test)
acc, prec, rec, f1, cm = metrics(y_test, pred)
print(f"Accuracy: {acc:.4f}\nPrecision: {prec:.4f}\nRecall: {rec:.4f}\nF1 Score: {f1:.4f}")
plot_cm(cm)

# ------------------ User Input ------------------
try:
    user_hours = float(input("Enter study hours per day: "))
    user_marks = float(input("Enter marks scored: "))
    user_raw = np.array([[user_hours, user_marks]])
    user_scaled = scaler.transform(user_raw)
    user_pred = svm.predict(user_scaled)[0]
    user_label = "High Performer (1)" if user_pred==1 else "Low Performer (-1)"
    decision_val = svm.decision_function(user_scaled)[0]
    print(f"Prediction for user input: {user_label} (decision score={decision_val:.3f})")
except:
    user_scaled, user_label = None, None

visualize_svm(X_test, y_test, svm,
              user_point=user_scaled[0] if user_scaled is not None else None,
              user_label=user_label)

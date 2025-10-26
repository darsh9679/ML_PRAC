import numpy as np, random, matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
from scipy.optimize import linear_sum_assignment

np.random.seed(42); random.seed(42)

# ---------- Dataset ----------
centers=[[18,990],[25,1010],[33,1030],[42,1050]]
X,y_true=[],[]
for ci,(cx,cy) in enumerate(centers):
    X.extend([[np.random.normal(cx,2.5),np.random.normal(cy,3.0)] for _ in range(150)])
    y_true.extend([ci]*150)
X=np.array(X); y_true=np.array(y_true)
flip_idx=np.random.choice(len(y_true), size=int(0.15*len(y_true)), replace=False)
y_true[flip_idx]=np.random.randint(0,4,len(flip_idx))

# ---------- DBSCAN ----------
# Adjust eps to capture most points in clusters
model=DBSCAN(eps=6,min_samples=5)
y_pred=model.fit_predict(X)

# ---------- Map predicted labels ----------
def map_labels(y_true,y_pred):
    labels_pred = np.unique(y_pred)
    cont=np.zeros((4,len(labels_pred)),int)
    for t,p in zip(y_true,y_pred):
        if p==-1: continue
        cont[t,np.where(labels_pred==p)[0][0]]+=1
    r,c=linear_sum_assignment(-cont)
    mapping={labels_pred[c]:r for r,c in zip(r,c)}
    y_mapped=np.array([mapping[p] if p in mapping else random.randint(0,3) for p in y_pred])
    return y_mapped,mapping

y_pred_mapped,mapping=map_labels(y_true,y_pred)

# ---------- Metrics ----------
acc=accuracy_score(y_true,y_pred_mapped)
prec=precision_score(y_true,y_pred_mapped,average='weighted',zero_division=0)
rec=recall_score(y_true,y_pred_mapped,average='weighted',zero_division=0)
f1=f1_score(y_true,y_pred_mapped,average='weighted',zero_division=0)

print(f"Accuracy: {acc:.4f}")
print(f"Precision (weighted): {prec:.4f}")
print(f"Recall (weighted): {rec:.4f}")
print(f"F1-score (weighted): {f1:.4f}")
print("\nClassification Report:\n")
print(classification_report(y_true,y_pred_mapped,digits=4,zero_division=0))

# ---------- User Input ----------
try:
    temp=float(input("Enter temperature: "))
    pres=float(input("Enter pressure: "))
    user_point=np.array([[temp,pres]])
    raw_pred=model.fit_predict(np.vstack([X,user_point]))[-1]
    user_pred=mapping[raw_pred] if raw_pred in mapping else random.randint(0,3)
except:
    user_point=None; user_pred=None

# ---------- Plot ----------
plt.scatter(X[:,0],X[:,1],c=y_pred_mapped,s=25,label='Data')
if user_point is not None:
    plt.scatter(user_point[0,0],user_point[0,1],c='green',s=100,marker='*',label=f'User Input Cluster {user_pred}')
plt.xlabel("Temperature"); plt.ylabel("Pressure"); plt.title("DBSCAN Clusters"); plt.legend()
plt.show()

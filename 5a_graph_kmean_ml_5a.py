import numpy as np, random, matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
from scipy.optimize import linear_sum_assignment

np.random.seed(42); random.seed(42)

# ---------- Dataset ----------
centers=[[18,990],[25,1010],[33,1030],[42,1050]]
X,y_true=make_blobs(n_samples=600, centers=centers, cluster_std=[2.5,2.5,2.8,3.0], random_state=101)
flip_idx=np.random.choice(len(y_true), size=int(0.15*len(y_true)), replace=False)
y_true[flip_idx]=np.random.randint(0,4,len(flip_idx))

# ---------- K-Means ----------
kmeans=KMeans(n_clusters=4, random_state=0,n_init=5,max_iter=200)
y_pred=kmeans.fit_predict(X)

# ---------- Map predicted labels ----------
def map_labels(y_true,y_pred):
    cont=np.zeros((4,4),int)
    for t,p in zip(y_true,y_pred): cont[t,p]+=1
    r,c=linear_sum_assignment(-cont)
    mapping={c:r for r,c in zip(r,c)}
    return np.array([mapping[p] for p in y_pred]), mapping

y_pred_mapped,mapping=map_labels(y_true,y_pred)

# ---------- Metrics ----------
acc=accuracy_score(y_true,y_pred_mapped)
prec=precision_score(y_true,y_pred_mapped,average='weighted',zero_division=0)
rec=recall_score(y_true,y_pred_mapped,average='weighted',zero_division=0)
f1=f1_score(y_true,y_pred_mapped,average='weighted',zero_division=0)
print(f"Accuracy: {acc:.4f}")
print(f"Precision: {prec:.4f}, Recall: {rec:.4f}, F1-score: {f1:.4f}")
print(classification_report(y_true,y_pred_mapped,digits=4))

# ---------- User Input ----------
try:
    temp=float(input("Enter temperature: "))
    pres=float(input("Enter pressure: "))
    user_point=np.array([[temp,pres]])
    raw_pred=kmeans.predict(user_point)[0]
    user_pred=mapping[raw_pred]
except:
    user_point=None; user_pred=None

# ---------- Plot ----------
plt.scatter(X[:,0],X[:,1],c=y_pred_mapped,s=25,label='Data')
if user_point is not None:
    plt.scatter(user_point[0,0],user_point[0,1],c='green',s=100,marker='*',label=f'User Input Cluster {user_pred}')
plt.xlabel("Temperature"); plt.ylabel("Pressure"); plt.title("K-Means Clusters"); plt.legend()
plt.show()

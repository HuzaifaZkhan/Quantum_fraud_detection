import numpy as np
import pennylane as qml
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

X_train = np.load('X_train_pca.npy')
X_test = np.load('X_test_pca.npy')
y_train = np.load('y_train.npy')
y_test = np.load('y_test.npy')

n_qubits = X_train.shape[1]  # 4 qubits
print(f"Using {n_qubits} qubits")

dev_kernel = qml.device("lightning.qubit", wires=n_qubits)

projector = np.zeros((2 ** n_qubits, 2 ** n_qubits))
projector[0, 0] = 1

@qml.qnode(dev_kernel)
def kernel(x1, x2):
    qml.IQPEmbedding(x1, wires=range(n_qubits))
    qml.adjoint(qml.IQPEmbedding)(x2, wires=range(n_qubits))
    return qml.expval(qml.Hermitian(projector, wires=range(n_qubits)))

def kernel_matrix(A, B, label=""):
    total = len(A) * len(B)
    count = 0
    matrix = np.zeros((len(A), len(B)))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            matrix[i, j] = kernel(a, b)
            count += 1
        print(f"{label} Progress: {count}/{total} ({100*count/total:.1f}%)", end='\r', flush=True)
    print()
    return matrix

print("Sanity check kernel(x,x):", kernel(X_train[0], X_train[0]))

print("Computing training kernel matrix...")
K_train = kernel_matrix(X_train, X_train, label="Training")
print("Computing test kernel matrix...")
K_test = kernel_matrix(X_test, X_train, label="Testing")

qsvm = SVC(kernel='precomputed', probability=True)
qsvm.fit(K_train, y_train)

y_pred = qsvm.predict(K_test)
y_prob = qsvm.predict_proba(K_test)[:, 1]

results = {
    'accuracy': accuracy_score(y_test, y_pred),
    'precision': precision_score(y_test, y_pred),
    'recall': recall_score(y_test, y_pred),
    'f1': f1_score(y_test, y_pred),
    'roc_auc': roc_auc_score(y_test, y_prob)
}

np.save('results_iqp.npy', results)
np.save('y_pred_iqp.npy', y_pred)
np.save('y_prob_iqp.npy', y_prob)

print("QSVM IQP Encoding Complete!")
for metric, value in results.items():
    print(f"{metric}: {value:.4f}")
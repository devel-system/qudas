"""Direct: 古典 RBF カーネル SVM（scikit-learn）と、PennyLane 量子カーネル手書き。"""

from __future__ import annotations

import numpy as np
import pennylane as qml
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC


X_train = np.array([[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.6, 2.4]])
y_train = np.array([0, 0, 1, 1])
X_test = np.array([[0.15, 0.18], [2.5, 2.45]])
y_test = np.array([0, 1])


def classical_rbf():
    clf = SVC(kernel="rbf", gamma="scale")
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    return accuracy_score(y_test, pred), pred


def pennylane_kernel_matrix(X, Y=None):
    Y = X if Y is None else Y
    n_qubits = X.shape[1]
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def state(x):
        for i, xi in enumerate(x):
            qml.RY(float(xi), wires=i)
        return qml.state()

    K = np.zeros((len(X), len(Y)))
    states_x = [state(x) for x in X]
    states_y = states_x if Y is X else [state(y) for y in Y]
    for i, sx in enumerate(states_x):
        for j, sy in enumerate(states_y):
            K[i, j] = float(np.abs(np.vdot(sx, sy)) ** 2)
    return K


def quantum_kernel_svm():
    K_train = pennylane_kernel_matrix(X_train)
    K_test = pennylane_kernel_matrix(X_test, X_train)
    clf = SVC(kernel="precomputed")
    clf.fit(K_train, y_train)
    pred = clf.predict(K_test)
    return accuracy_score(y_test, pred), pred


def main() -> None:
    print("style=direct-sklearn-pennylane-kernel")
    acc_c, pred_c = classical_rbf()
    acc_q, pred_q = quantum_kernel_svm()
    print(f"classical_rbf_acc={acc_c} pred={pred_c.tolist()}")
    print(f"pennylane_kernel_acc={acc_q} pred={pred_q.tolist()}")
    print("note=no_common_result_schema_no_pipeline_exchange")


if __name__ == "__main__":
    main()

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import AdaBoostClassifier, VotingClassifier

# ============================================================
# Funções auxiliares
# ============================================================

def load_features_with_keys(features_dir):
    """
    Carrega .npy e retorna:
      X: vetor de features por PALAVRA
      y: rótulo do escritor
      doc: id do documento (01/02/03)
      base: prefixo do arquivo (para agrupar palavras da mesma carta)
    Ignora arquivos com shape inconsistente.
    """
    X, y, doc, base = [], [], [], []
    expected_dim = None

    for writer in os.listdir(features_dir):
        wdir = os.path.join(features_dir, writer)
        if not os.path.isdir(wdir):
            continue
        for file in os.listdir(wdir):
            if not file.endswith(".npy"):
                continue
            path = os.path.join(wdir, file)
            arr = np.load(path)

            # checa consistência dimensional
            if expected_dim is None:
                expected_dim = arr.shape[0]
            elif arr.shape[0] != expected_dim:
                print(f"⚠️  Ignorando {path} (dimensão {arr.shape[0]} ≠ esperada {expected_dim})")
                continue

            X.append(arr)
            y.append(writer)

            b = os.path.splitext(file)[0]
            if "_01" in b:
                doc.append("01")
                base.append(b.split("_line")[0])
            elif "_02" in b:
                doc.append("02")
                base.append(b.split("_line")[0])
            elif "_03" in b:
                doc.append("03")
                base.append(b.split("_line")[0])
            else:
                doc.append("00")
                base.append(b)

    X = np.stack(X).astype(np.float32)
    return X, np.array(y), np.array(doc), np.array(base)


def pool_by_document(X, y, base_ids):
    """
    Agrega todas as palavras do MESMO documento (base_id) do MESMO escritor:
    retorna:
      X_doc: concatenação [mean, std] por documento
      y_doc: escritor de cada doc
      g_doc: grupo (escritor) para CV sem vazamento
    """
    df = pd.DataFrame(X)
    df["writer"] = y
    df["base"] = base_ids

    pooled, pooled_y, pooled_g = [], [], []

    for (writer, base), group in df.groupby(["writer", "base"]):
        gnum = group.drop(columns=["writer", "base"]).to_numpy(dtype=np.float32)
        mean = gnum.mean(axis=0)
        std = gnum.std(axis=0)
        pooled.append(np.concatenate([mean, std], axis=0))
        pooled_y.append(writer)
        pooled_g.append(writer)  # agrupamento por escritor

    return np.stack(pooled).astype(np.float32), np.array(pooled_y), np.array(pooled_g)


# ============================================================
# Avaliação com múltiplos modelos
# ============================================================

def evaluate_models(X_train, y_train, g_train, X_test, y_test):
    # Normalização
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # PCA (mantém 95% da variância)
    pca = PCA(n_components=0.95, svd_solver="full", random_state=42)
    X_train = pca.fit_transform(X_train)
    X_test = pca.transform(X_test)

    # ===== SVM com busca leve de hiperparâmetros =====
    svm = SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42)
    param_grid = {"C": [1, 5, 10], "gamma": ["scale", 0.1, 0.01]}
    cv = GroupKFold(n_splits=3)
    grid = GridSearchCV(svm, param_grid, cv=cv.split(X_train, y_train, groups=g_train),
                        scoring="accuracy", n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)
    best_svm = grid.best_estimator_

    # ===== KNN =====
    knn = KNeighborsClassifier(n_neighbors=3, metric="cosine", n_jobs=-1)
    knn.fit(X_train, y_train)

    # ===== Decision Tree =====
    dt = DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=42)
    dt.fit(X_train, y_train)

    # ===== Naive Bayes =====
    nb = GaussianNB()
    nb.fit(X_train, y_train)

    # ===== AdaBoost =====
    ada = AdaBoostClassifier(n_estimators=100, random_state=42)
    ada.fit(X_train, y_train)

    # ===== Hard Voting =====
    hard_vote = VotingClassifier(
        estimators=[
            ("dt", dt),
            ("knn", knn),
            ("svm", best_svm),
            ("nb", nb),
            ("ada", ada)
        ],
        voting="hard"
    )
    hard_vote.fit(X_train, y_train)

    # Predições
    preds = {
        "Decision Tree": dt.predict(X_test),
        "k-NN": knn.predict(X_test),
        "SVM": best_svm.predict(X_test),
        "Naive Bayes": nb.predict(X_test),
        "AdaBoost": ada.predict(X_test),
        "Hard Voting": hard_vote.predict(X_test),
    }

    accs = {k: accuracy_score(y_test, v) * 100.0 for k, v in preds.items()}
    best_model = max(accs, key=accs.get)

    return accs, best_model, scaler, pca, best_svm, knn, dt, nb, ada, hard_vote


# ============================================================
# MAIN
# ============================================================

def main():
    base_dir = "features"
    train_dir = os.path.join(base_dir, "train")
    test_dir = os.path.join(base_dir, "test")

    # Carrega features por PALAVRA
    Xtr, ytr, dtr, btr = load_features_with_keys(train_dir)
    Xte, yte, dte, bte = load_features_with_keys(test_dir)

    # Agrupa por DOCUMENTO (mean + std)
    Xtr_doc, ytr_doc, gtr_doc = pool_by_document(Xtr, ytr, btr)
    Xte_doc, yte_doc, _ = pool_by_document(Xte, yte, bte)

    # Treina e avalia todos os modelos
    accs, best, scaler, pca, svm, knn, dt, nb, ada, hard_vote = evaluate_models(
        Xtr_doc, ytr_doc, gtr_doc, Xte_doc, yte_doc
    )

    # Relatório
    print("\n============================================================")
    print("🎯 RESULTADOS FINAIS (por DOCUMENTO — mean+std)")
    print("============================================================")
    for k, v in accs.items():
        print(f"   {k:15s}: {v:.2f}%")
    print(f"\n🏆 MELHOR MODELO: {best}\n")


if __name__ == "__main__":
    main()

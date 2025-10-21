import os
import numpy as np
import joblib
import pandas as pd
from src.classifier import Classifier
from sklearn.preprocessing import StandardScaler

def load_features_labels(features_dir):
    features, labels = [], []
    for writer in os.listdir(features_dir):
        writer_dir = os.path.join(features_dir, writer)
        if not os.path.isdir(writer_dir):
            continue
        for file in os.listdir(writer_dir):
            if file.endswith(".npy"):
                arr = np.load(os.path.join(writer_dir, file))
                features.append(arr)
                labels.append(writer)
    return np.array(features, dtype=np.float32), np.array(labels)

def main():
    base_dir = "features"
    train_dir = os.path.join(base_dir, "train")
    test_dir = os.path.join(base_dir, "test")

    # ---------- Carregar features ----------
    train_features_array, train_labels_array = load_features_labels(train_dir)
    test_features_array, test_labels_array = load_features_labels(test_dir)

    # ---------- Agrupar features por escritor ----------
    train_df = pd.DataFrame(train_features_array)
    train_df["writer"] = train_labels_array
    train_grouped = train_df.groupby("writer").mean()
    train_features_array = train_grouped.values
    train_labels_array = train_grouped.index.values

    test_df = pd.DataFrame(test_features_array)
    test_df["writer"] = test_labels_array
    test_grouped = test_df.groupby("writer").mean()
    test_features_array = test_grouped.values
    test_labels_array = test_grouped.index.values

    # ---------- Normalização ----------
    scaler = StandardScaler()
    train_features_array = scaler.fit_transform(train_features_array)
    test_features_array = scaler.transform(test_features_array)

    # ---------- Treinamento ----------
    classifier = Classifier()
    classifier.train(train_features_array, train_labels_array)

    # ---------- Avaliação ----------
    results = classifier.evaluate_all(test_features_array, test_labels_array)

    print("\n============================================================")
    print("🎯 RESULTADOS FINAIS")
    print("============================================================")
    print("\n📊 MODELOS INDIVIDUAIS:")
    for name, acc in results["individual"].items():
        print(f"   {name:15s}: {acc:.2f}%")

    print("\n📊 MÉTODOS ENSEMBLE:")
    for name, acc in results["ensemble"].items():
        print(f"   {name:15s}: {acc:.2f}%")

    print(f"\n🏆 MELHOR MODELO: {results['best_model']} ({results['best_score']:.2f}%)")

if __name__ == "__main__":
    main()

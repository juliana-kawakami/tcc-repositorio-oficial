from sklearn.ensemble import AdaBoostClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from src.preprocessing import Preprocessing
from src.graph_creation import GraphKPGraph
import numpy as np


class Classifier:
    def __init__(self):
        # ===== MODELOS INDIVIDUAIS =====
        self.decision_tree = DecisionTreeClassifier(max_depth=20, random_state=42)
        self.knn = KNeighborsClassifier(n_neighbors=5, weights='distance', n_jobs=-1)
        self.svm = SVC(kernel="rbf", probability=True, gamma="scale", C=5, random_state=42)
        self.naive_bayes = GaussianNB()

        # ===== ENSEMBLES =====
        self.adaboost = AdaBoostClassifier(
            n_estimators=100,
            random_state=42
        )

        self.hard_voting = VotingClassifier(
            estimators=[
                ('dt', self.decision_tree),
                ('knn', self.knn),
                ('svm', self.svm),
                ('nb', self.naive_bayes)
            ],
            voting='hard',
            n_jobs=-1
        )

        self.feature_scaler = StandardScaler()

    def train(self, features, labels):
        """Treina todos os modelos"""
        print("🔧 Pré-processamento...")
        features_scaled = self.feature_scaler.fit_transform(features)

        print("🤖 Treinando Decision Tree...")
        self.decision_tree.fit(features_scaled, labels)

        print("🤖 Treinando k-NN...")
        self.knn.fit(features_scaled, labels)

        print("🤖 Treinando SVM...")
        self.svm.fit(features_scaled, labels)

        print("🤖 Treinando Naive Bayes...")
        self.naive_bayes.fit(features_scaled, labels)

        print("🤖 Treinando AdaBoost (Boosting)...")
        self.adaboost.fit(features_scaled, labels)

        print("🤖 Treinando Hard Voting...")
        self.hard_voting.fit(features_scaled, labels)

    def predict(self, features):
        """Retorna as predições de todos os modelos"""
        features_scaled = self.feature_scaler.transform(features)
        preds = {}

        preds['decision_tree'] = self.decision_tree.predict(features_scaled)
        preds['knn'] = self.knn.predict(features_scaled)
        preds['svm'] = self.svm.predict(features_scaled)
        preds['naive_bayes'] = self.naive_bayes.predict(features_scaled)
        preds['adaboost'] = self.adaboost.predict(features_scaled)
        preds['hard_voting'] = self.hard_voting.predict(features_scaled)

        return preds

    def evaluate_all(self, X_test, y_test):
        """Avalia todos os classificadores e retorna métricas"""
        results = {"individual": {}, "ensemble": {}}

        print("\n============================================================")
        print("🎯 RESULTADOS FINAIS")
        print("============================================================")

        # Modelos individuais
        print("\n📊 MODELOS INDIVIDUAIS:")
        for name, model in [
            ("Decision Tree", self.decision_tree),
            ("k-NN", self.knn),
            ("SVM", self.svm),
            ("Naive Bayes", self.naive_bayes),
        ]:
            try:
                y_pred = model.predict(X_test)
                acc = accuracy_score(y_test, y_pred) * 100
                results["individual"][name] = acc
                print(f"   {name:15s}: {acc:.2f}%")
            except Exception as e:
                print(f"   ❌ Erro avaliando {name}: {e}")

        # Ensembles
        print("\n📊 MÉTODOS ENSEMBLE:")
        for name, model in [
            ("AdaBoost", self.adaboost),
            ("Hard Voting", self.hard_voting),
        ]:
            try:
                y_pred = model.predict(X_test)
                acc = accuracy_score(y_test, y_pred) * 100
                results["ensemble"][name] = acc
                print(f"   {name:15s}: {acc:.2f}%")
            except Exception as e:
                print(f"   ❌ Erro avaliando {name}: {e}")

        # Melhor modelo
        all_scores = {**results["individual"], **results["ensemble"]}
        best_model = max(all_scores, key=all_scores.get)
        results["best_model"] = best_model
        results["best_score"] = all_scores[best_model]

        print(f"\n🏆 MELHOR MODELO: {best_model} ({results['best_score']:.2f}%)")

        return results

    @staticmethod
    def extract_graph_features(image):
        """Extrai características estruturais do grafo (11 features do artigo)."""
        try:
            skeleton = Preprocessing.skeletonize_image(image, save_step=False)
            graph_obj = GraphKPGraph()
            keypoints_sequences = graph_obj.detect_keypoints(skeleton, return_sequences=True)

            if not keypoints_sequences or not keypoints_sequences[0]:
                return np.zeros(11)

            graph_obj.create_graph_from_sequences(keypoints_sequences)
            graph = graph_obj.graph
            if graph.number_of_nodes() == 0:
                return np.zeros(11)

            features = []
            # 1–4 Características do grafo
            features.append(graph.number_of_nodes())
            features.append(graph.number_of_edges())

            n_nodes = graph.number_of_nodes()
            max_possible_edges = n_nodes * (n_nodes - 1) / 2 if n_nodes > 1 else 1
            features.append(graph.number_of_edges() / max_possible_edges)

            angles = [np.arctan2(graph.nodes[v]["pos"][1] - graph.nodes[u]["pos"][1],
                                 graph.nodes[v]["pos"][0] - graph.nodes[u]["pos"][0])
                      for u, v in graph.edges()]
            features.append(np.std(angles) if angles else 0)

            # 5–8 características da palavra
            features.append(len(keypoints_sequences))
            edge_lengths = [data['weight'] for _, _, data in graph.edges(data=True)]
            total_edge_length = sum(edge_lengths)
            features.append(total_edge_length)
            features.append(np.std(edge_lengths) if edge_lengths else 0)

            x_coords = [graph.nodes[n]["pos"][0] for n in graph.nodes()]
            y_coords = [graph.nodes[n]["pos"][1] for n in graph.nodes()]
            width = max(x_coords) - min(x_coords) + 1
            height = max(y_coords) - min(y_coords) + 1
            area = width * height
            perimeter = total_edge_length
            compactness = area / (perimeter ** 2 + 1e-6)
            features.append(compactness)

            # 9–11 características da linha
            features.append(width / (height + 1e-6))
            features.append(height)
            x_center = np.mean(x_coords)
            horizontal_balance = np.mean([abs(x - x_center) for x in x_coords])
            features.append(horizontal_balance)

            return np.array(features)
        except Exception as e:
            print(f"      ❌ Erro extraindo features do grafo: {e}")
            return np.zeros(11)

from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, StackingClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.preprocessing import StandardScaler
from src.preprocessing import Preprocessing
from sklearn.decomposition import PCA
from src.graph_creation import GraphKPGraph
from scipy.spatial.distance import euclidean
import numpy as np
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, StackingClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

class Classifier:
    def __init__(self):
        # ===== MODELOS INDIVIDUAIS DO ARTIGO =====
        self.decision_tree = DecisionTreeClassifier(
            max_depth=20, 
            random_state=42
        )
        
        self.knn = KNeighborsClassifier(
            n_neighbors=5,
            weights='distance',
            n_jobs=-1
        )
        
        from sklearn.svm import SVC
        self.svm = SVC(kernel="rbf", probability=True, gamma="scale", C=5)

        
        self.naive_bayes = GaussianNB()
        
        # ===== ENSEMBLE METHODS DO ARTIGO =====
        
        # 1. PARALLEL ENSEMBLE (Bagging) - Random Forest
        # self.random_forest = RandomForestClassifier(
        #     n_estimators=100,
        #     max_depth=20,
        #     random_state=42,
        #     n_jobs=-1
        # )
        
        # 2. SEQUENTIAL ENSEMBLE (Boosting) - AdaBoost
        self.adaboost = AdaBoostClassifier(
            n_estimators=100,
            random_state=42
        )
        
        # 3. STACKING ENSEMBLE (como no paper)
        # self.stacking = StackingClassifier(
        #     estimators=[
        #         ('dt', self.decision_tree),
        #         ('knn', self.knn), 
        #         ('svm', self.svm),
        #         ('nb', self.naive_bayes)
        #     ],
        #     final_estimator=LogisticRegression(max_iter=1000),
        #     cv=5,
        #     n_jobs=-1
        # )
        
        # 4. HARD VOTING ENSEMBLE (mencionado no paper)
        self.hard_voting = VotingClassifier(
            estimators=[
                # ('rf', self.random_forest),
                ('dt', self.decision_tree),
                ('knn', self.knn),
                ('svm', self.svm),
                ('nb', self.naive_bayes)
            ],
            voting='hard',
            n_jobs=-1
        )
        
        # Pré-processamento
        self.feature_scaler = StandardScaler()

    def train(self, features, labels):
        """Treina TODOS os modelos do artigo"""
        print("🔧 Pré-processamento...")
        features_scaled = self.feature_scaler.fit_transform(features)
        
        
        # Treinar modelos individuais
        print("🤖 Treinando Decision Tree...")
        self.decision_tree.fit(features_scaled, labels)
        
        print("🤖 Treinando k-NN...")
        self.knn.fit(features_scaled, labels)  # k-NN precisa dos dados originais escalados
        
        print("🤖 Treinando SVM...")
        self.svm.fit(features_scaled, labels)
        
        print("🤖 Treinando Naive Bayes...")
        self.naive_bayes.fit(features_scaled, labels)
        
        # Treinar ensemble methods
        # print("🤖 Treinando Random Forest (Bagging)...")
        # self.random_forest.fit(features_scaled, labels)
        
        print("🤖 Treinando AdaBoost (Boosting)...")
        self.adaboost.fit(features_scaled, labels)
        
        # print("🤖 Treinando Stacking...")
        # self.stacking.fit(features_scaled, labels)
        
        print("🤖 Treinando Hard Voting...")
        self.hard_voting.fit(features_scaled, labels)

    def predict(self, features):
        """Faz previsões com TODOS os modelos"""
        features_scaled = self.feature_scaler.transform(features)
        
        predictions = {}
        
        # Modelos individuais
        predictions['decision_tree'] = self.decision_tree.predict(features_scaled)
        predictions['knn'] = self.knn.predict(features_scaled)  # k-NN usa dados escalados
        predictions['svm'] = self.svm.predict(features_scaled)
        predictions['naive_bayes'] = self.naive_bayes.predict(features_scaled)
        
        # Ensemble methods
        # predictions['random_forest'] = self.random_forest.predict(features_scaled)
        predictions['adaboost'] = self.adaboost.predict(features_scaled)
        # predictions['stacking'] = self.stacking.predict(features_scaled)
        predictions['hard_voting'] = self.hard_voting.predict(features_scaled)
        
        return predictions
    
    @staticmethod
    def extract_graph_features(image):
        """
        Extrai características ESTRUTURAIS do grafo conforme o artigo
        """
        try:
            # 1. Gerar esqueleto (JÁ IMPLEMENTADO)
            skeleton = Preprocessing.skeletonize_image(image, save_step=False)
            
            # 2. Detectar KeyPoints e criar grafo (JÁ IMPLEMENTADO)
            graph_obj = GraphKPGraph()
            keypoints_sequences = graph_obj.detect_keypoints(skeleton, return_sequences=True)
            
            if not keypoints_sequences or not keypoints_sequences[0]:
                return np.zeros(11)
            
            # 3. Criar grafo (JÁ IMPLEMENTADO)
            graph_obj.create_graph_from_sequences(keypoints_sequences)
            graph = graph_obj.graph
            
            if graph.number_of_nodes() == 0:
                return np.zeros(11)
                
            # 4. ✅ EXTRAIR CARACTERÍSTICAS DO GRAFO (ARTIGO)
            features = []
            
            # ===== CHARACTER FEATURES (4) =====
            # 1. Complexidade estrutural (número de KeyPoints)
            features.append(graph.number_of_nodes())
            
            # 2. Conectividade (número de conexões entre KeyPoints)
            features.append(graph.number_of_edges())
            
            # 3. Densidade do grafo (quão conectado é)
            n_nodes = graph.number_of_nodes()
            if n_nodes > 1:
                max_possible_edges = n_nodes * (n_nodes - 1) / 2
                graph_density = graph.number_of_edges() / max_possible_edges
            else:
                graph_density = 0
            features.append(graph_density)
            
            # 4. Variabilidade angular (como o escritor faz curvas)
            angles = []
            for u, v in graph.edges():
                x1, y1 = graph.nodes[u]["pos"]
                x2, y2 = graph.nodes[v]["pos"]
                # Ângulo entre pontos consecutivos
                angle = np.arctan2(y2 - y1, x2 - x1)
                angles.append(angle)
            features.append(np.std(angles) if angles else 0)
            
            # ===== WORD FEATURES (4) =====
            # 5. Número de componentes (quantos traços separados)
            features.append(len(keypoints_sequences))
            
            # 6. Comprimento total do traço
            total_edge_length = sum(data['weight'] for _, _, data in graph.edges(data=True))
            features.append(total_edge_length)
            
            # 7. Regularidade do traço (variação nos comprimentos)
            edge_lengths = [data['weight'] for _, _, data in graph.edges(data=True)]
            features.append(np.std(edge_lengths) if edge_lengths else 0)
            
            # 8. Compactidade (área vs perímetro)
            # Encontrar bounding box dos KeyPoints
            x_coords = [graph.nodes[n]["pos"][0] for n in graph.nodes()]
            y_coords = [graph.nodes[n]["pos"][1] for n in graph.nodes()]
            width = max(x_coords) - min(x_coords) + 1
            height = max(y_coords) - min(y_coords) + 1
            area = width * height
            perimeter = total_edge_length
            compactness = area / (perimeter ** 2 + 1e-6)  # Evitar divisão por zero
            features.append(compactness)
            
            # ===== LINE FEATURES (3) =====
            # 9. Proporção largura/altura (formato do caractere)
            features.append(width / (height + 1e-6))
            
            # 10. Extensão vertical (altura da escrita)
            features.append(height)
            
            # 11. Balanceamento horizontal (simetria)
            x_center = np.mean(x_coords)
            horizontal_balance = np.mean([abs(x - x_center) for x in x_coords])
            features.append(horizontal_balance)
            
            print(f"      📊 Features do grafo: {[f'{f:.2f}' for f in features]}")
            return np.array(features)
            
        except Exception as e:
            print(f"      ❌ Erro extraindo features do grafo: {e}")
            return np.zeros(11)
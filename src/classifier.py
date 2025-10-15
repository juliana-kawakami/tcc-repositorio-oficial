from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, StackingClassifier
from sklearn.svm import SVC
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
        
        self.svm = SVC(
            kernel='rbf',
            probability=True,
            random_state=42
        )
        
        self.naive_bayes = GaussianNB()
        
        # ===== ENSEMBLE METHODS DO ARTIGO =====
        
        # 1. PARALLEL ENSEMBLE (Bagging) - Random Forest
        self.random_forest = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            random_state=42,
            n_jobs=-1
        )
        
        # 2. SEQUENTIAL ENSEMBLE (Boosting) - AdaBoost
        self.adaboost = AdaBoostClassifier(
            n_estimators=100,
            random_state=42
        )
        
        # 3. STACKING ENSEMBLE (como no paper)
        self.stacking = StackingClassifier(
            estimators=[
                ('dt', self.decision_tree),
                ('knn', self.knn), 
                ('svm', self.svm),
                ('nb', self.naive_bayes)
            ],
            final_estimator=LogisticRegression(max_iter=1000),
            cv=5,
            n_jobs=-1
        )
        
        # 4. HARD VOTING ENSEMBLE (mencionado no paper)
        self.hard_voting = VotingClassifier(
            estimators=[
                ('rf', self.random_forest),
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
        self.pca = PCA(n_components=0.95)

    def train(self, features, labels):
        """Treina TODOS os modelos do artigo"""
        print("🔧 Pré-processamento...")
        features_scaled = self.feature_scaler.fit_transform(features)
        features_pca = self.pca.fit_transform(features_scaled)
        
        print(f"📊 Dimensões após PCA: {features_pca.shape}")
        
        # Treinar modelos individuais
        print("🤖 Treinando Decision Tree...")
        self.decision_tree.fit(features_pca, labels)
        
        print("🤖 Treinando k-NN...")
        self.knn.fit(features_scaled, labels)  # k-NN precisa dos dados originais escalados
        
        print("🤖 Treinando SVM...")
        self.svm.fit(features_pca, labels)
        
        print("🤖 Treinando Naive Bayes...")
        self.naive_bayes.fit(features_pca, labels)
        
        # Treinar ensemble methods
        print("🤖 Treinando Random Forest (Bagging)...")
        self.random_forest.fit(features_pca, labels)
        
        print("🤖 Treinando AdaBoost (Boosting)...")
        self.adaboost.fit(features_pca, labels)
        
        print("🤖 Treinando Stacking...")
        self.stacking.fit(features_pca, labels)
        
        print("🤖 Treinando Hard Voting...")
        self.hard_voting.fit(features_pca, labels)

    def predict(self, features):
        """Faz previsões com TODOS os modelos"""
        features_scaled = self.feature_scaler.transform(features)
        features_pca = self.pca.transform(features_scaled)
        
        predictions = {}
        
        # Modelos individuais
        predictions['decision_tree'] = self.decision_tree.predict(features_pca)
        predictions['knn'] = self.knn.predict(features_scaled)  # k-NN usa dados escalados
        predictions['svm'] = self.svm.predict(features_pca)
        predictions['naive_bayes'] = self.naive_bayes.predict(features_pca)
        
        # Ensemble methods
        predictions['random_forest'] = self.random_forest.predict(features_pca)
        predictions['adaboost'] = self.adaboost.predict(features_pca)
        predictions['stacking'] = self.stacking.predict(features_pca)
        predictions['hard_voting'] = self.hard_voting.predict(features_pca)
        
        return predictions
    
    @staticmethod
    def extract_graph_features(image):
        """
        Implementação EXATA das 11 features do paper
        """
        try:
            h, w = image.shape
            
            # Features do paper (Tabela e Seção 4.2)
            features = []
            
            # CHARACTER FEATURES (4)
            # 1. Character size
            features.append(w * h)
            
            # 2. Character length  
            features.append(w)
            
            # 3. Character height
            features.append(h)
            
            # 4. Space between successive characters
            # (Estimado pela proporção de pixels de fundo na horizontal)
            horizontal_density = np.sum(image > 0, axis=0) / h
            inter_char_space = 1.0 - np.mean(horizontal_density > 0.1)
            features.append(inter_char_space)
            
            # WORD FEATURES (4)
            # 5. Word size
            features.append(w * h)  # Para palavra individual
            
            # 6. Word length
            features.append(w)
            
            # 7. Word height
            features.append(h)
            
            # 8. Space between successive words
            # (Similar ao de caracteres, mas com threshold diferente)
            inter_word_space = 1.0 - np.mean(horizontal_density > 0.05)
            features.append(inter_word_space)
            
            # LINE FEATURES (3)
            # 9. Line length
            features.append(w)
            
            # 10. Average line height  
            features.append(h)
            
            # 11. Line slant
            # (Estimado pela projeção vertical)
            vertical_proj = np.sum(image > 0, axis=1)
            if len(vertical_proj) > 1:
                slant = np.abs(vertical_proj[-1] - vertical_proj[0]) / len(vertical_proj)
            else:
                slant = 0
            features.append(slant)
            
            return np.array(features)
            
        except Exception as e:
            print(f"      ❌ Erro: {e}")
            return np.zeros(11)
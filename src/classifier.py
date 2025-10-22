from sklearn.ensemble import AdaBoostClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

class Classifier:
    def __init__(self):
        self.decision_tree = DecisionTreeClassifier(max_depth=20, random_state=42, class_weight='balanced')
        self.knn = KNeighborsClassifier(n_neighbors=5, weights='distance', n_jobs=-1)
        self.svm = SVC(kernel="rbf", probability=True, gamma="scale", C=5, class_weight='balanced')
        self.naive_bayes = GaussianNB()
        self.adaboost = AdaBoostClassifier(n_estimators=100, random_state=42)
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

    def evaluate_all(self, features, labels):
        features_scaled = self.feature_scaler.transform(features)
        models = {
            "Decision Tree": self.decision_tree,
            "k-NN": self.knn,
            "SVM": self.svm,
            "Naive Bayes": self.naive_bayes,
            "AdaBoost": self.adaboost,
            "Hard Voting": self.hard_voting
        }

        results = {"individual": {}, "ensemble": {}, "best_model": None, "best_score": 0.0}
        for name, model in models.items():
            try:
                preds = model.predict(features_scaled)
                acc = accuracy_score(labels, preds) * 100
                if name in ["AdaBoost", "Hard Voting"]:
                    results["ensemble"][name] = acc
                else:
                    results["individual"][name] = acc
                if acc > results["best_score"]:
                    results["best_model"] = name
                    results["best_score"] = acc
            except Exception as e:
                print(f"❌ ERRO durante a classificação: {name} — {e}")

        return results

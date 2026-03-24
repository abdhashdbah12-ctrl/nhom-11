from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.ensemble import RandomForestClassifier

class SemiSupervisedModel:

    def train(self, X, y):

        base = RandomForestClassifier()

        model = SelfTrainingClassifier(base)

        model.fit(X, y)

        return model
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import pandas as pd


class SupervisedModel:

    def train(self, X, y):

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestClassifier()

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        # feature importance
        importances = model.feature_importances_

        feat = pd.Series(importances, index=X.columns)

        feat.nlargest(10).plot(kind="barh")

        plt.title("Top Feature Importance")

        plt.show()

        return y_test, y_pred
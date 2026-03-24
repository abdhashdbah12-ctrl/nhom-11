from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns


class Evaluator:

    def evaluate(self, y_true, y_pred):

        acc = accuracy_score(y_true, y_pred)

        print("Accuracy:", acc)

        print("\nClassification Report:")
        print(classification_report(y_true, y_pred))

        cm = confusion_matrix(y_true, y_pred)

        print("\nConfusion Matrix:")
        print(cm)

        # vẽ confusion matrix
        plt.figure(figsize=(6,4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")

        plt.show()
import yaml

from src.data.loader import DataLoader
from src.data.cleaner import DataCleaner
from src.features.builder import FeatureBuilder

from src.mining.association import AssociationMiner
from src.mining.clustering import ClusteringModel

from src.models.supervised import SupervisedModel
from src.models.semi_supervised import SemiSupervisedModel

from src.evaluation.metrics import Evaluator
from src.evaluation.visualization import Visualizer
    

def main():

    config = yaml.safe_load(open("configs/params.yaml"))

    # ================= LOAD DATA =================
    loader = DataLoader(config["data"]["raw_path"])
    df = loader.load_data()

    cleaner = DataCleaner()
    df = cleaner.clean(df)

    builder = FeatureBuilder()
    df = builder.encode(df)

    print("Data shape:", df.shape)

    # ================= VISUALIZATION =================
    print("\n===== VISUALIZATION =====")

    viz = Visualizer()

    viz.hotel_distribution(df)

    viz.cancellation_distribution(df)

    viz.lead_time_distribution(df)

    viz.adr_distribution(df)

    viz.stay_distribution(df)

    viz.correlation_heatmap(df)

    # ================= ASSOCIATION =================
    print("\n===== ASSOCIATION =====")

    assoc = AssociationMiner()
    rules = assoc.mine_rules(df)

    print(rules.head())

    # ================= CLUSTERING =================
    print("\n===== CLUSTERING =====")

    cluster_features = [
        "lead_time",
        "adr",
        "adults",
        "children",
        "stays_in_week_nights",
        "stays_in_weekend_nights"
    ]

    features = df[cluster_features].fillna(0)

    clustering = ClusteringModel()
    labels = clustering.cluster(features)

    print("Clusters:", len(set(labels)))

    # ================= CLASSIFICATION =================
    print("\n===== CLASSIFICATION =====")

    y = df["is_canceled"]
    X = df.drop("is_canceled", axis=1)

    model = SupervisedModel()
    y_test, y_pred = model.train(X, y)

    evaluator = Evaluator()
    evaluator.evaluate(y_test, y_pred)

    # ================= SEMI SUPERVISED =================
    print("\n===== SEMI SUPERVISED =====")

    semi = SemiSupervisedModel()
    semi.train(X, y)

    print("\nDone")


if __name__ == "__main__":
    main()
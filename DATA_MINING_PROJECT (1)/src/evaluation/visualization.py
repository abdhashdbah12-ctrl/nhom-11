import matplotlib.pyplot as plt
import seaborn as sns


class Visualizer:

    def hotel_distribution(self, df):

        plt.figure()
        sns.countplot(x="hotel", data=df)
        plt.title("Hotel Type Distribution")
        plt.show()


    def cancellation_distribution(self, df):

        plt.figure()
        sns.countplot(x="is_canceled", data=df)
        plt.title("Booking Cancellation Distribution")
        plt.show()


    def lead_time_distribution(self, df):

        plt.figure()
        sns.histplot(df["lead_time"], bins=50)
        plt.title("Lead Time Distribution")
        plt.show()


    def adr_distribution(self, df):

        plt.figure()
        sns.histplot(df["adr"], bins=50)
        plt.title("ADR Distribution")
        plt.show()


    def stay_distribution(self, df):

        plt.figure()
        sns.histplot(df["stays_in_week_nights"], bins=30)
        plt.title("Week Night Stay Distribution")
        plt.show()


    def correlation_heatmap(self, df):

        plt.figure(figsize=(12,8))
        corr = df.corr(numeric_only=True)

        sns.heatmap(
            corr,
            cmap="coolwarm"
        )

        plt.title("Correlation Matrix of Hotel Data")
        plt.show()
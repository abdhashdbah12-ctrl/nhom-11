from mlxtend.frequent_patterns import apriori
from mlxtend.frequent_patterns import association_rules


class AssociationMiner:

    def mine_rules(self, df):

        # chỉ lấy một số cột quan trọng
        cols = [
            "is_canceled",
            "adults",
            "children",
            "stays_in_week_nights",
            "previous_cancellations"
        ]

        # nếu thiếu cột thì bỏ
        cols = [c for c in cols if c in df.columns]

        df_bin = df[cols].astype(bool)

        # tăng min_support để giảm số rule
        frequent = apriori(
            df_bin,
            min_support=0.4,
            use_colnames=True,
            max_len=2
        )

        rules = association_rules(
            frequent,
            metric="confidence",
            min_threshold=0.7
        )

        return rules
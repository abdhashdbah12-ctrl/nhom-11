class DataCleaner:

    def clean(self, df):

        # xử lý missing values

        if "children" in df.columns:
            df["children"] = df["children"].fillna(0)

        if "country" in df.columns:
            df["country"] = df["country"].fillna("Unknown")

        if "agent" in df.columns:
            df["agent"] = df["agent"].fillna(0)

        if "company" in df.columns:
            df["company"] = df["company"].fillna(0)

        # xử lý tất cả NaN còn lại
        df = df.fillna(0)

        # bỏ trùng
        df = df.drop_duplicates()

        return df
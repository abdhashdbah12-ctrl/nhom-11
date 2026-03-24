from sklearn.preprocessing import LabelEncoder

class FeatureBuilder:

    def encode(self, df):

        le = LabelEncoder()

        for col in df.select_dtypes(include="object").columns:
            df[col] = le.fit_transform(df[col].astype(str))

        return df
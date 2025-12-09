import pandas as pd
from sksurv.datasets import load_breast_cancer

# Load data
X, y = load_breast_cancer()

# Convert y (structured array) into a DataFrame
y_df = pd.DataFrame(y)

# Combine X and y into one DataFrame
df = pd.concat([y_df, pd.DataFrame(X, columns=X.columns)], axis=1)

# Save to CSV
df.to_csv("data/breast_cancer_survival.csv", index=False)


## reload
import pandas as pd
import numpy as np

from sksurv.preprocessing import OneHotEncoder

# Load the CSV
df = pd.read_csv("data/breast_cancer_survival.csv")
df.head()

# Convert y DataFrame into structured array
y = np.array(
    list(zip(df["e.tdm"].astype(bool), df["t.tdm"])),
    dtype=[("e.tdm", "bool"), ("t.tdm", "<f8")]
)

# keep just predictor variables
X = df.drop(columns=["e.tdm", "t.tdm"])  # predictors

# Convert object columns to categorical
for col in X.select_dtypes(include="object").columns:
    X[col] = X[col].astype("category")

# make categorial variables dummy/indicators
Xt = OneHotEncoder().fit_transform(X)



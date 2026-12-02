import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

data = {
    "order_id": [101, 102, 103, 104, 105, 106,
                 107, 108, 109, 110, 111, 112],

    "restaurant_rating": [4.5, 4.2, None, 3.8, 4.7, 4.0,
                          None, 4.3, 3.5, 4.8, 4.1, 3.9],

    "payment_method": ["Cash", "Card", "Wallet", "Cash",
                       "Card", "Wallet", "Cash", "Card",
                       "Wallet", "Cash", "Card", "Wallet"],

    "cuisine_type": ["Indian", "Chinese", "Italian", "Fast Food",
                     "Indian", "Chinese", "Italian", "Fast Food",
                     "Indian", "Chinese", "Italian", "Fast Food"],

    "order_value": [250, 400, 350, 150, 500, 300,
                    200, 450, 600, 180, 320, 280]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

df["restaurant_rating"] = df["restaurant_rating"].fillna(
    df["restaurant_rating"].mean()
)

print("\nMissing Values After Imputation:")
print(df.isnull().sum())

df = pd.get_dummies(
    df,
    columns=["payment_method", "cuisine_type"],
    dtype=int
)

scaler = MinMaxScaler()

df[["restaurant_rating", "order_value"]] = scaler.fit_transform(
    df[["restaurant_rating", "order_value"]]
)

print("\nFinal Preprocessed Dataset:")
print(df)

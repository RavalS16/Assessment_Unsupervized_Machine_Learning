
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

np.random.seed(42)

n = 200

df = pd.DataFrame({
    "order_value": np.random.uniform(100, 1000, n),
    "delivery_distance_km": np.random.uniform(1, 20, n),
    "hour_of_day": np.random.randint(0, 24, n),
    "restaurant_rating": np.random.uniform(2.5, 5.0, n)
})

risk_score = (
    df["delivery_distance_km"] * 0.5
    + (5 - df["restaurant_rating"]) * 3
    + df["hour_of_day"].apply(
        lambda hour: 5 if hour in [12, 13, 19, 20, 21] else 0
    )
)

df["cancelled"] = 0
cancelled_index = risk_score.nlargest(45).index
df.loc[cancelled_index, "cancelled"] = 1

print("Dataset:")
print(df.head())

print("\nCancellation Distribution:")
print(df["cancelled"].value_counts())

X = df.drop("cancelled", axis=1)
y = df["cancelled"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix:")
print("                 Predicted Not Cancelled   Predicted Cancelled")
print(f"Actual Not Cancelled       {tn}                    {fp}")
print(f"Actual Cancelled          {fn}                    {tp}")

print("\nConfusion Matrix Values:")
print("True Negative (TN):", tn)
print("False Positive (FP):", fp)
print("False Negative (FN):", fn)
print("True Positive (TP):", tp)

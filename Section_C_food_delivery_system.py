
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

np.random.seed(42)

# Create sample order dataset
n = 200

orders = pd.DataFrame({
    "order_value": np.random.uniform(100, 1500, n),
    "delivery_distance_km": np.random.uniform(1, 20, n),
    "restaurant_rating": np.random.uniform(2.5, 5.0, n),
    "hour_of_day": np.random.randint(0, 24, n)
})

risk_score = (
    orders["delivery_distance_km"] * 0.5
    + (5 - orders["restaurant_rating"]) * 3
    + orders["hour_of_day"].apply(
        lambda hour: 5 if hour in [12, 13, 19, 20, 21] else 0
    )
)

orders["cancelled"] = 0
cancelled_index = risk_score.nlargest(45).index
orders.loc[cancelled_index, "cancelled"] = 1

# Train cancellation classifier
X = orders[
    ["order_value", "delivery_distance_km", "restaurant_rating"]
]

y = orders["cancelled"]

classifier = RandomForestClassifier(
    random_state=42,
    n_estimators=100
)

classifier.fit(X, y)

# Create sample customer dataset
customers = pd.DataFrame({
    "monthly_orders": np.concatenate([
        np.random.randint(1, 6, 60),
        np.random.randint(8, 16, 60),
        np.random.randint(18, 31, 60)
    ]),

    "avg_order_value": np.concatenate([
        np.random.normal(250, 40, 60),
        np.random.normal(600, 80, 60),
        np.random.normal(1100, 120, 60)
    ]),

    "avg_delivery_rating": np.concatenate([
        np.random.normal(4.5, 0.2, 60),
        np.random.normal(4.0, 0.3, 60),
        np.random.normal(4.7, 0.15, 60)
    ])
})

customers["avg_delivery_rating"] = (
    customers["avg_delivery_rating"].clip(1, 5)
)

# Statistical Summary
def statistical_summary():

    print("\nSTATISTICAL SUMMARY")

    columns = ["order_value", "delivery_distance_km"]

    for column in columns:

        mean_value = orders[column].mean()
        median_value = orders[column].median()
        std_value = orders[column].std()

        print("\nColumn:", column)
        print("Mean:", round(mean_value, 2))
        print("Median:", round(median_value, 2))
        print("Standard Deviation:", round(std_value, 2))

        if mean_value > median_value:
            print("Skewness Direction: Right-skewed")
            print("Interpretation: Higher values pull the mean upwards.")

        elif mean_value < median_value:
            print("Skewness Direction: Left-skewed")
            print("Interpretation: Lower values pull the mean downwards.")

        else:
            print("Skewness Direction: Approximately symmetrical")

# Predict Cancellation Risk
def predict_cancellation():

    print("\nPREDICT CANCELLATION RISK")

    try:
        order_value = float(input("Enter order value: "))
        distance = float(input("Enter delivery distance in km: "))
        rating = float(input("Enter restaurant rating (1 to 5): "))

        if not 1 <= order_value <= 10000:
            print("Error: Order value must be between 1 and 10000.")
            return

        if not 0.1 <= distance <= 100:
            print("Error: Distance must be between 0.1 and 100 km.")
            return

        if not 1 <= rating <= 5:
            print("Error: Restaurant rating must be between 1 and 5.")
            return

        new_order = pd.DataFrame({
            "order_value": [order_value],
            "delivery_distance_km": [distance],
            "restaurant_rating": [rating]
        })

        prediction = classifier.predict(new_order)[0]
        probability = classifier.predict_proba(new_order)[0][1]

        if prediction == 1:
            print("Result: High Cancellation Risk")
        else:
            print("Result: Low Cancellation Risk")

        print("Cancellation Probability:",
              round(probability * 100, 2), "%")

    except ValueError:
        print("Error: Please enter valid numeric values.")

# Customer Segmentation
def customer_segmentation():

    print("\nCUSTOMER SEGMENTATION")

    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(customers)

    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    customers["cluster"] = kmeans.fit_predict(scaled_data)

    print("\nCustomer Count in Each Cluster:")
    print(customers["cluster"].value_counts().sort_index())

    centroids = scaler.inverse_transform(
        kmeans.cluster_centers_
    )

    centroid_df = pd.DataFrame(
        centroids,
        columns=[
            "monthly_orders",
            "avg_order_value",
            "avg_delivery_rating"
        ]
    )

    print("\nCluster Centroids:")
    print(centroid_df.round(2))

# Main Menu
while True:

    print("\n" + "=" * 45)
    print(" FOOD DELIVERY CUSTOMER INTELLIGENCE SYSTEM")
    print("=" * 45)

    print("1. View Statistical Summary")
    print("2. Predict Cancellation Risk for a New Order")
    print("3. Run Customer Segmentation")
    print("4. Exit")

    choice = input("\nEnter your choice (1-4): ")

    if choice == "1":
        statistical_summary()

    elif choice == "2":
        predict_cancellation()

    elif choice == "3":
        customer_segmentation()

    elif choice == "4":
        print("Thank you for using the system!")
        break

    else:
        print("Invalid choice. Please select 1, 2, 3 or 4.")

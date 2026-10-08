import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

X = np.array([
    [3, 550, 8],
    [4, 580, 10],
    [5, 600, 12],
    [6, 620, 15],
    [7, 650, 12],
    [8, 680, 15],
    [9, 700, 18],
    [10, 720, 20],
    [12, 750, 18],
    [15, 780, 20],
    [18, 800, 25],
    [20, 820, 30]
])

y = np.array([
    0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Actual Values    :", y_test)
print("Predicted Values :", y_pred)
print("Accuracy         :", accuracy)

new_customer = np.array([
    [11, 735, 17]
])

new_customer_scaled = scaler.transform(new_customer)

prediction = knn.predict(new_customer_scaled)

if prediction[0] == 1:
    print("Loan Prediction: APPROVED")
else:
    print("Loan Prediction: REJECTED")

plt.figure(figsize=(8, 5))

plt.scatter(
    X[y == 0, 0],
    X[y == 0, 1],
    label="Loan Rejected"
)

plt.scatter(
    X[y == 1, 0],
    X[y == 1, 1],
    label="Loan Approved"
)

if prediction[0] == 1:
    plt.scatter(
        new_customer[0, 0],
        new_customer[0, 1],
        marker="*",
        s=250,
        label="New Customer"
    )
else:
    plt.scatter(
        new_customer[0, 0],
        new_customer[0, 1],
        marker="x",
        s=250,
        label="New Customer"
    )

plt.xlabel("Income (₹ Lakhs)")
plt.ylabel("Credit Score")
plt.title("K-NN Loan Prediction")
plt.legend()
plt.grid(True)
plt.show()

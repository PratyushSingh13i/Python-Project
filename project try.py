import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import tkinter as tk
from tkinter import filedialog

# ------------------------- 1. Choose CSV file -------------------------
root = tk.Tk()
root.withdraw()
file_path = filedialog.askopenfilename(title="Select CSV File")
df = pd.read_csv(file_path)

print("\nCSV Loaded Successfully!\n")
print(df.head())
print("\nAvailable Columns:", df.columns.tolist())

# ------------------------- 2. Ask user for target column -------------------------
target = input("\nEnter the column you want to PREDICT: ")
while target not in df.columns:
    print("Invalid column! Try again.")
    target = input("Enter the target column name: ")

# ------------------------- 3. Label encoding for categorical data -------------------------
df = df.copy()
le_dict = {}
for col in df.columns:
    if df[col].dtype == "object":
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

print("\nCategorical columns converted to numeric.")

# ------------------------- 4. Train-test split -------------------------
X = df.drop(target, axis=1)
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ------------------------- 5. Models -------------------------
models = {
    "Linear Regression": LinearRegression(),
    "KNN Regression": Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=5))]),
    "Decision Tree Regression": DecisionTreeRegressor(random_state=42),
    "Lasso Regression": Lasso(alpha=0.1),
    "Ridge Regression": Ridge(alpha=1.0)
}

# ------------------------- 6. Train + evaluate -------------------------
def evaluate(name, y_true, y_pred):
    print(f"\n{name}:")
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f" MAE: {mae}")
    print(f" MSE: {mse}")
    print(f" RMSE: {rmse}")
    print(f" R2 Score: {r2}")

best_model = None
best_r2 = -999

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    evaluate(name, y_test, y_pred)

    if r2_score(y_test, y_pred) > best_r2:
        best_r2 = r2_score(y_test, y_pred)
        best_model = (name, model)

print("\n-----------------------------------------")
print(" BEST MODEL =", best_model[0])
print("-----------------------------------------")

# ------------------------- 7. Plot for best model -------------------------
y_pred_best = best_model[1].predict(X_test)
plt.scatter(y_test, y_pred_best)
plt.xlabel("True Values")
plt.ylabel("Predicted Values")
plt.title(f"{best_model[0]} - True vs Predicted")
plt.show()

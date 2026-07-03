# Import required libraries
import pandas as pd

# Used to split the data into training and testing
from sklearn.model_selection import train_test_split

# Linear Regression algorithm
from sklearn.linear_model import LinearRegression

# -------------------------------------
# STEP 1: Load the dataset
# -------------------------------------

data = pd.read_csv("house_prices.csv")

print("Dataset Loaded Successfully!")
print(data)

# -------------------------------------
# STEP 2: Select Features and Target
# -------------------------------------

# Inputs
X = data[["Size", "Bedrooms"]]

# Output
y = data["Price"]

# -------------------------------------
# STEP 3: Split the Dataset
# -------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------------
# STEP 4: Create the Model
# -------------------------------------

model = LinearRegression()

# -------------------------------------
# STEP 5: Train the Model
# -------------------------------------

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# -------------------------------------
# STEP 6: Check Accuracy
# -------------------------------------

accuracy = model.score(X_test, y_test)

print("\nModel Accuracy:")

print(accuracy)

# -------------------------------------
# STEP 7: Predict a New House Price
# -------------------------------------

size = float(input("\nEnter house size (square feet): "))

bedrooms = int(input("Enter number of bedrooms: "))

prediction = model.predict([[size, bedrooms]])

print("\nEstimated House Price:")

print("$", round(prediction[0], 2))

import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# --------------------------------
# 1. Load Dataset
# --------------------------------

dataset_path = (r"D:\hotel\Dataset-Hotel Booking Cancellation Prediction1.csv")

if not os.path.exists(dataset_path):
    raise FileNotFoundError(
        f"Dataset not found: {dataset_path}"
    )

df = pd.read_csv(dataset_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("\nDataset columns:")
print(df.columns.tolist())

# --------------------------------
# 2. Select Features and Target
# --------------------------------

features = [
    "no_of_adults",
    "no_of_children",
    "no_of_weekend_nights",
    "no_of_week_nights",
    "type_of_meal_plan",
    "required_car_parking_space",
    "room_type_reserved",
    "lead_time",
    "arrival_year",
    "arrival_month",
    "arrival_date",
    "market_segment_type",
    "repeated_guest",
    "no_of_previous_cancellations",
    "no_of_previous_bookings_not_canceled",
    "avg_price_per_room",
    "no_of_special_requests"
]

target = "booking_status"

# Remove missing target values
df = df.dropna(subset=[target]).copy()

# Prepare input and output
X = df[features]

y = df[target].astype(str).str.strip().map({
    "Not_Canceled": 0,
    "Canceled": 1
})

# Remove invalid target labels
valid_rows = y.notna()

X = X.loc[valid_rows]
y = y.loc[valid_rows].astype(int)

print("\nInput features:", len(features))
print("Target column:", target)

print("\nTarget distribution:")
print(y.value_counts())

# --------------------------------
# 3. Identify Feature Types
# --------------------------------

categorical_features = [
    "type_of_meal_plan",
    "room_type_reserved",
    "market_segment_type"
]

numerical_features = [
    col for col in features
    if col not in categorical_features
]

# --------------------------------
# 4. Data Preprocessing
# --------------------------------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# --------------------------------
# 5. Create Random Forest Model
# --------------------------------

model = Pipeline(steps=[
    ("preprocessor", preprocessor),

    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ))
])

# --------------------------------
# 6. Split Dataset
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

# --------------------------------
# 7. Train Model
# --------------------------------

print("\nTraining Random Forest Model...")

model.fit(X_train, y_train)

print("Model training completed!")

# --------------------------------
# 8. Evaluate Model
# --------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Not Canceled", "Canceled"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred))

# --------------------------------
# 9. Save Trained Model
# --------------------------------

model_path = r"D:\hotel\model.pkl"

joblib.dump(model, model_path)

print("\n================================")
print("MODEL SAVED SUCCESSFULLY!")
print("Saved location:", model_path)
print("================================")

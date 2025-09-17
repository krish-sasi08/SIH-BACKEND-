import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor
import joblib
import numpy as np

# --- 1. Load the data from your CSV file ---
df = pd.read_csv('Processed.csv')

# --- 2. Make all column names lowercase and replace spaces with underscores ---
# This is a good practice to prevent future errors
df.columns = df.columns.str.lower().str.replace(' ', '_')
print(df.columns)

# --- 3. Define the features (X) and target (y) with the correct names ---
# Use the exact lowercase names from the printout above
X = df[['soil_type', 'crop', 'rainfall_mm', 'temperature_celsius', 'fertilizer_used']]
y = df['yield_tons_per_hectare']

# --- 4. Preprocess categorical features (One-Hot Encoding) ---
# Add 'crop' to the list of categorical features
categorical_features = ['soil_type', 'crop', 'fertilizer_used']
one_hot_encoder = OneHotEncoder(handle_unknown='ignore', drop='first')
X_categorical = one_hot_encoder.fit_transform(X[categorical_features]).toarray()

X_processed = np.concatenate([X.drop(columns=categorical_features), X_categorical], axis=1)

# --- 5. Split data into training and testing sets ---
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.2, random_state=42
)

# --- 6. Train the XGBoost model ---
model = XGBRegressor(objective='reg:squarederror')
model.fit(X_train, y_train)

print("Model training complete!")

# --- 7. Save the trained model and the encoder ---
joblib.dump(model, 'model.pkl')
joblib.dump(one_hot_encoder, 'encoder.pkl')
print("Model and encoder saved as model.pkl and encoder.pkl")
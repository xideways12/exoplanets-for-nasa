import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Download the dataset (you may need to update the URL if it changes)
url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,pl_orbper,pl_rade,pl_bmasse,pl_orbeccen+from+ps&format=csv"
df = pd.read_csv(url)

# Preprocess the data
df.dropna(inplace=True)
X = df[['pl_orbper', 'pl_rade', 'pl_bmasse', 'pl_orbeccen']]
y = (df['pl_bmasse'] > 10).astype(int)  # Classify as potential exoplanet if mass > 10 Earth masses

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# Evaluate the model
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model accuracy: {accuracy:.2f}")

# Save the model and scaler
joblib.dump(model, 'exoplanet_model.joblib')
joblib.dump(scaler, 'scaler.joblib')
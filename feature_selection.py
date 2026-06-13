import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier # We'll use this temporarily for importance scores

# --- 1. Load Processed Data and Feature Names ---
print("Loading processed data and feature names...")
X_train_processed_df = pd.read_csv('X_train_processed.csv')
y_train = pd.read_csv('y_train.csv')['label'] # Load as Series
X_test_processed_df = pd.read_csv('X_test_processed.csv')
y_test = pd.read_csv('y_test.csv')['label'] # Load as Series
all_feature_names = joblib.load('all_feature_names.joblib')

# Ensure the DataFrames have the correct column names
X_train_processed_df.columns = all_feature_names
X_test_processed_df.columns = all_feature_names

print(f"Original number of features: {X_train_processed_df.shape[1]}")

# --- 2. Train a Temporary Random Forest for Feature Importance ---
print("Training a temporary Random Forest to get feature importances...")
# We use a RandomForestClassifier. n_estimators is the number of trees.
# random_state ensures we get the same results every time.
temp_rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1) # n_jobs=-1 uses all CPU cores
temp_rf_model.fit(X_train_processed_df, y_train)

# --- 3. Get Feature Importances ---
print("Calculating feature importance scores...")
importances = temp_rf_model.feature_importances_

# Create a Series for easier sorting and viewing
feature_importances = pd.Series(importances, index=all_feature_names)

# Sort the features by importance in descending order
sorted_importances = feature_importances.sort_values(ascending=False)

print("\nTop 20 Features by Importance:")
print(sorted_importances.head(20))

# --- 4. Visualize Feature Importances ---
plt.figure(figsize=(12, 8))
sns.barplot(x=sorted_importances.head(20).values, y=sorted_importances.head(20).index, palette='viridis')
plt.title('Top 20 Most Important Features', fontsize=16)
plt.xlabel('Importance Score', fontsize=14)
plt.ylabel('Feature Name', fontsize=14)
plt.show()

# --- 5. Select Top 15 Features ---
num_top_features = 15 # We decided on 15 features in our objectives
top_15_features = sorted_importances.head(num_top_features).index.tolist()

print(f"\nSelected Top {num_top_features} Features:")
for i, feature in enumerate(top_15_features):
    print(f"{i+1}. {feature}")

# --- 6. Create New Datasets with Only Top 15 Features ---
print("\nCreating new datasets with only the top 15 features...")
X_train_selected = X_train_processed_df[top_15_features]
X_test_selected = X_test_processed_df[top_15_features]

print(f"Shape of X_train_selected: {X_train_selected.shape}")
print(f"Shape of X_test_selected: {X_test_selected.shape}")

# --- 7. Save Selected Features and the List of Top Features ---
print("\nSaving selected data and top features list...")
X_train_selected.to_csv('X_train_selected.csv', index=False)
X_test_selected.to_csv('X_test_selected.csv', index=False)
joblib.dump(top_15_features, 'top_15_features.joblib') # Save the list of feature names

print("Feature selection complete. Reduced datasets and top features list saved.")
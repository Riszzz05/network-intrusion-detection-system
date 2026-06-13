import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
import numpy as np
import joblib # To save the preprocessor and label encoder
import os # For file existence checks

# --- 1. Define Column Names ---
# This list has 43 names to match your data file structure (features + label + difficulty_score)
col_names = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty_score"
]

# --- 2. Load Datasets ---
print("Loading datasets...")
train_file = "KDDTrain+.txt"
test_file = "KDDTest+.txt"

if not os.path.exists(train_file) or not os.path.exists(test_file):
    print(f"Error: Dataset files ({train_file} or {test_file}) not found. Please ensure they are in the same directory.")
    exit()

df_train = pd.read_csv(train_file, header=None, names=col_names)
df_test = pd.read_csv(test_file, header=None, names=col_names)

# --- 3. Initial Cleaning: Drop 'difficulty_score' and Encode Labels for MULTICLASS ---
print("Performing initial cleaning and encoding labels for multiclass classification...")
df_train.drop('difficulty_score', axis=1, inplace=True)
df_test.drop('difficulty_score', axis=1, inplace=True)

# --- FIX for 'saint' error: Combine labels from both training and test sets ---
# This ensures LabelEncoder learns ALL possible labels before transforming.
all_labels = pd.concat([df_train['label'], df_test['label']])

# Initialize LabelEncoder for multiclass labels
label_encoder = LabelEncoder()

# Fit the encoder on the COMBINED set of all possible labels
label_encoder.fit(all_labels)

# Now, transform the training and test labels separately using the fully-fitted encoder
y_train = label_encoder.transform(df_train['label'])
y_test = label_encoder.transform(df_test['label'])
# --- END FIX ---


# Save the fitted label_encoder. This is essential for converting numerical predictions
# back to human-readable attack names in the final demo application.
joblib.dump(label_encoder, 'label_encoder.joblib')

print("\n--- Label Encoding Mapping ---")
# Limit the display to the first 25 classes for brevity, as there can be many attack types.
# You can remove [:25] to print all if you wish.
for i, class_name in enumerate(label_encoder.classes_[:25]):
    print(f"'{class_name}' -> {i}")
if len(label_encoder.classes_) > 25:
    print(f"... and {len(label_encoder.classes_) - 25} more types.")
print("------------------------------")


# Drop the original 'label' column from the feature sets (X_train, X_test)
# as we now have the numerical labels in y_train and y_test.
X_train = df_train.drop('label', axis=1)
X_test = df_test.drop('label', axis=1)

# --- 4. Identify Categorical and Numerical Features ---
categorical_features = X_train.select_dtypes(include=['object']).columns
numerical_features = X_train.select_dtypes(include=['int64', 'float64']).columns

print(f"\nCategorical features identified: {list(categorical_features)}")
print(f"Numerical features identified: {list(numerical_features)}")

# --- 5. One-Hot Encode Categorical Features ---
print("\nOne-hot encoding categorical features...")

# ColumnTransformer to apply OneHotEncoder to categorical features and pass through numerical.
preprocessor = ColumnTransformer(
    transformers=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ],
    remainder='passthrough'
)

# Fit the preprocessor ONLY on the training data to learn categories.
X_train_processed = preprocessor.fit_transform(X_train)

# Transform the test data using the SAME fitted preprocessor.
X_test_processed = preprocessor.transform(X_test)

# Get the new column names after one-hot encoding for creating DataFrames.
# This part is crucial for making the processed data human-readable and for feature selection.
ohe_feature_names = preprocessor.named_transformers_['onehot'].get_feature_names_out(categorical_features)
all_feature_names = np.concatenate([ohe_feature_names, numerical_features])

# Convert processed arrays back to DataFrames for easier handling in subsequent steps.
X_train_processed_df = pd.DataFrame(X_train_processed, columns=all_feature_names)
X_test_processed_df = pd.DataFrame(X_test_processed, columns=all_feature_names)

print("\nShape after one-hot encoding:")
print(f"X_train_processed_df shape: {X_train_processed_df.shape}")
print(f"X_test_processed_df shape: {X_test_processed_df.shape}")
print("\nFirst 5 rows of processed training features:")
print(X_train_processed_df.head())

# --- 6. Save Processed Data, Preprocessor, and Label Encoder ---
print("\nSaving processed data, preprocessor, and label encoder...")
X_train_processed_df.to_csv('X_train_processed.csv', index=False)
pd.DataFrame(y_train, columns=['label']).to_csv('y_train.csv', index=False)
X_test_processed_df.to_csv('X_test_processed.csv', index=False)
pd.DataFrame(y_test, columns=['label']).to_csv('y_test.csv', index=False)

joblib.dump(preprocessor, 'preprocessor.joblib')
joblib.dump(all_feature_names, 'all_feature_names.joblib') # Saving all feature names, useful for feature selection step

print("Preprocessing complete. All necessary data and transformers saved.")
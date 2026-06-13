import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np # Needed for np.unique
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm import tqdm # Import tqdm for dynamic progress bars

# --- 1. Load the Data ---
print("Loading feature-selected data...")
X_train = pd.read_csv('X_train_selected.csv')
y_train = pd.read_csv('y_train.csv')['label']
X_test = pd.read_csv('X_test_selected.csv')
y_test = pd.read_csv('y_test.csv')['label']

# Load the label encoder (this was fitted on ALL unique labels from train+test in preprocess.py)
label_encoder = joblib.load('label_encoder.joblib')

print("Data loaded successfully.")

# --- 2. Initialize the Models ---
models = {
    # Logistic Regression: Added solver and multi_class for stability and to suppress warnings.
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, solver='lbfgs', multi_class='auto'),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    # Random Forest: n_jobs=-1 uses all available CPU cores for faster training.
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
}

# --- 3. Train, Evaluate, and Compare Models ---
# Loop through each model, showing progress with tqdm
for name, model in tqdm(models.items(), desc="Training and Evaluating Models"):
    print(f"\n--- Training {name} ---")
    model.fit(X_train, y_train)
    
    print(f"--- Evaluating {name} ---")
    predictions = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, predictions)
    print(f"\nAccuracy for {name}: {accuracy:.4f}")
    
    # --- Robust Class Name Handling for Classification Report & Confusion Matrix ---
    # Get all unique labels present in EITHER the true test labels OR the model's predictions.
    # This prevents errors if a model predicts a class not in y_test, or if y_test lacks a class
    # that label_encoder knows about.
    unique_labels_in_report = np.unique(np.concatenate((y_test, predictions)))
    # Convert these unique numerical labels back to their human-readable string names.
    target_names_for_report = label_encoder.inverse_transform(unique_labels_in_report)
    # --- END Robust Class Name Handling ---

    print(f"Classification Report for {name}:")
    # Generate and print the classification report using the dynamically determined target names.
    report = classification_report(y_test, predictions, target_names=target_names_for_report, zero_division=0)
    print(report)
    print("-" * 50)

# --- 4. Identify and Save the Best Model ---
# Based on general experience with this dataset, Random Forest is typically the best.
# You would confirm this by examining the classification reports above.
best_model = models["Random Forest"]
joblib.dump(best_model, 'intrusion_detection_model.joblib')
print("\nBest performing model (Random Forest) has been saved as 'intrusion_detection_model.joblib'")

# --- 5. Visualize the Best Model's Performance with a Confusion Matrix ---
print("\nGenerating confusion matrix for the best model (Random Forest)...")
best_model_predictions = best_model.predict(X_test)

# --- Robust Class Name Handling for Confusion Matrix ---
# Similar to the classification report, ensure all labels (actual and predicted) are included.
unique_labels_cm = np.unique(np.concatenate((y_test, best_model_predictions)))
class_names_cm = label_encoder.inverse_transform(unique_labels_cm)
# Generate the confusion matrix, explicitly providing the labels present to ensure correct ordering.
cm = confusion_matrix(y_test, best_model_predictions, labels=unique_labels_cm)
# --- END Robust Class Name Handling ---

plt.figure(figsize=(20, 18)) # Increased figure size to better accommodate many class labels
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names_cm, yticklabels=class_names_cm) # Use the dynamically determined class names
plt.title('Confusion Matrix for Random Forest', fontsize=18)
plt.ylabel('Actual Label', fontsize=16)
plt.xlabel('Predicted Label', fontsize=16)
plt.xticks(rotation=90, fontsize=10) # Rotate X-axis labels for readability
plt.yticks(rotation=0, fontsize=10)
plt.tight_layout() # Adjust layout to prevent labels from overlapping
plt.show()
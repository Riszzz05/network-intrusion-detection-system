import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
import joblib
import os

# --- 1. Define Column Names ---
# These are the 41 features that the user will input or are present in raw data for prediction
FEATURE_COL_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate"
]

# --- 2. Load Pretrained Components ---
# These will be loaded once when the application starts
preprocessor = None
label_encoder = None
top_15_features = None
model = None
all_feature_names_from_prep = None # Needed for column mapping after one-hot encoding

def load_components():
    global preprocessor, label_encoder, top_15_features, model, all_feature_names_from_prep
    try:
        print("Attempting to load model components...")
        preprocessor = joblib.load('preprocessor.joblib')
        label_encoder = joblib.load('label_encoder.joblib')
        top_15_features = joblib.load('top_15_features.joblib')
        model = joblib.load('intrusion_detection_model.joblib') # Assumes file is named this
        all_feature_names_from_prep = joblib.load('all_feature_names.joblib')
        print("All model components loaded successfully.")
        return True
    except FileNotFoundError as e:
        messagebox.showerror("Loading Error", f"Error loading a component: {e}\n"
                                               "Please ensure you have run preprocess.py, feature_selection.py, and train_evaluate.py first, "
                                               "and that 'intrusion_detection_model_optimized.joblib' exists.")
        return False
    except Exception as e:
        messagebox.showerror("Loading Error", f"An unexpected error occurred while loading components: {e}")
        return False

# --- 3. Function to Preprocess New Raw Data ---
def preprocess_new_data(new_raw_df):
    """
    Applies the same preprocessing steps as during training to new raw data.
    """
    # 1. Drop 'difficulty_score' and 'label' (if present, though they shouldn't be for new input)
    df_processed = new_raw_df.copy()
    # Note: These drops are mostly defensive, new raw input usually won't have them.
    if 'difficulty_score' in df_processed.columns:
        df_processed.drop('difficulty_score', axis=1, inplace=True)
    if 'label' in df_processed.columns:
        df_processed.drop('label', axis=1, inplace=True)

    # 2. Apply the preprocessor (OneHotEncoder and passthrough numerical)
    X_processed_array = preprocessor.transform(df_processed)

    # Reconstruct DataFrame with correct column names (crucial for feature selection)
    X_processed_df = pd.DataFrame(X_processed_array, columns=all_feature_names_from_prep)

    # 3. Select only the top 15 features
    X_selected = X_processed_df[top_15_features]

    return X_selected

# --- 4. Prediction Logic ---
def predict_intrusion_from_input(input_values):
    """
    Takes a list of raw input values and predicts its class.
    """
    if len(input_values) != len(FEATURE_COL_NAMES):
        return f"Error: Expected {len(FEATURE_COL_NAMES)} input values, got {len(input_values)}."
    
    # Create a DataFrame from the input values
    raw_input_df = pd.DataFrame([input_values], columns=FEATURE_COL_NAMES)
    
    # Preprocess the input
    processed_features = preprocess_new_data(raw_input_df)
    
    # Make prediction
    prediction_numeric = model.predict(processed_features)
    
    # Convert numeric prediction back to human-readable label
    prediction_label = label_encoder.inverse_transform(prediction_numeric)
    
    return prediction_label[0]

# --- 5. Tkinter GUI Application ---
class IntrusionDetectorApp:
    def __init__(self, master):
        self.master = master
        master.title("Network Intrusion Detection System")
        master.geometry("900x700") # Adjusted window size for better visibility

        self.style = ttk.Style()
        self.style.theme_use('clam') # Modern looking theme
        self.style.configure('TFrame', background='#f0f0f0')
        self.style.configure('TLabel', background='#f0f0f0', font=('Arial', 10))
        self.style.configure('TButton', font=('Arial', 10, 'bold'))
        self.style.configure('TEntry', font=('Arial', 10))
        self.style.configure('Prediction.TLabel', background='#f0f0f0', font=('Arial', 14, 'bold'), 
                             wraplength=850, justify='center')

        self.input_entries = {} # Dictionary to store Entry widgets for each feature

        self.create_widgets()
        self.populate_default_values() # Optional: Pre-fill with a sample for easy testing

    def create_widgets(self):
        # Header
        header_frame = ttk.Frame(self.master, padding="10 10 10 10")
        header_frame.pack(fill='x', padx=10, pady=(10,0))
        ttk.Label(header_frame, text="Enter Network Connection Features", 
                  font=('Arial', 16, 'bold'), anchor='center').pack(pady=5)
        
        # Input Frame - Use a Canvas with a Scrollbar for many entries
        canvas = tk.Canvas(self.master, borderwidth=0, background="#f8f8f8")
        vscroll = ttk.Scrollbar(self.master, orient="vertical", command=canvas.yview)
        canvas_frame = ttk.Frame(canvas, padding="10 10 10 10") # Frame inside the canvas

        vscroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True, padx=10, pady=5)
        canvas.create_window((0, 0), window=canvas_frame, anchor="nw", width=canvas.winfo_width()) # Initial width setting

        # Configure the scroll region and update window width on canvas resize
        canvas_frame.bind("<Configure>", lambda e: canvas.configure(
            scrollregion=canvas.bbox("all")
        ))
        canvas.bind('<Configure>', lambda e: canvas.itemconfigure(
            canvas.create_window((0, 0), window=canvas_frame, anchor="nw"), width=e.width
        ))
        canvas.configure(yscrollcommand=vscroll.set)

        # Feature Input Grid
        row_num = 0
        col_count = 2 # Number of columns for feature input
        for i, feature_name in enumerate(FEATURE_COL_NAMES):
            frame = ttk.Frame(canvas_frame)
            frame.grid(row=row_num // col_count, column=row_num % col_count, sticky='ew', padx=5, pady=2)
            
            ttk.Label(frame, text=f"{feature_name}:", width=20, anchor='w').pack(side='left', padx=(0,5))
            entry = ttk.Entry(frame, width=25)
            entry.pack(side='right', expand=True, fill='x')
            self.input_entries[feature_name] = entry
            row_num += 1
        
        # Prediction Output
        self.result_label = ttk.Label(self.master, text="Prediction: Awaiting input...", 
                                      style='Prediction.TLabel', foreground='blue')
        self.result_label.pack(pady=15, fill='x', padx=10)

        # Buttons
        button_frame = ttk.Frame(self.master, padding="10 0 10 10")
        button_frame.pack(fill='x', pady=5, padx=10)
        
        predict_button = ttk.Button(button_frame, text="Predict Intrusion", command=self.on_predict)
        predict_button.pack(side='left', expand=True, padx=5)

        clear_button = ttk.Button(button_frame, text="Clear Inputs", command=self.clear_inputs)
        clear_button.pack(side='left', expand=True, padx=5)

    def populate_default_values(self):
        # Example: A 'neptune' attack from KDDTrain+.txt
        default_values_neptune = [
            "0", "tcp", "http", "SF", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0",
            "1", "1", "0.00", "0.00", "0.00", "0.00", "1.00", "0.00", "0.00", "255", "255", "1.00", "0.00", "0.00", "0.00",
            "0.00", "0.00", "0.00", "0.00"
        ]

        # Use the sample to pre-fill.
        for i, feature_name in enumerate(FEATURE_COL_NAMES):
            self.input_entries[feature_name].insert(0, default_values_neptune[i])

    def clear_inputs(self):
        for feature_name in FEATURE_COL_NAMES:
            self.input_entries[feature_name].delete(0, tk.END)
        self.result_label.config(text="Prediction: Awaiting input...", foreground='blue')

    def on_predict(self):
        input_values = []
        for feature_name in FEATURE_COL_NAMES:
            value = self.input_entries[feature_name].get()
            if not value:
                messagebox.showerror("Input Error", f"Please enter a value for '{feature_name}'.")
                return

            # Attempt to convert to appropriate type for numerical features
            try:
                if feature_name in ["duration", "src_bytes", "dst_bytes", "land", "wrong_fragment", 
                                    "urgent", "hot", "num_failed_logins", "logged_in", 
                                    "num_compromised", "root_shell", "su_attempted", "num_root", 
                                    "num_file_creations", "num_shells", "num_access_files", 
                                    "num_outbound_cmds", "is_host_login", "is_guest_login", 
                                    "count", "srv_count", "dst_host_count", "dst_host_srv_count"]:
                    input_values.append(int(value))
                elif feature_name in ["serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate", 
                                      "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", 
                                      "dst_host_same_srv_rate", "dst_host_diff_srv_rate", 
                                      "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", 
                                      "dst_host_serror_rate", "dst_host_srv_serror_rate", 
                                      "dst_host_rerror_rate", "dst_host_srv_rerror_rate"]:
                    input_values.append(float(value))
                else: # Categorical features (protocol_type, service, flag) remain as strings
                    input_values.append(value)
            except ValueError:
                messagebox.showerror("Input Error", f"Invalid format for '{feature_name}'. Please enter a valid number.")
                return

        # Call the prediction function
        prediction = predict_intrusion_from_input(input_values)
        
        # Update result label based on prediction
        if "Error" in prediction:
            self.result_label.config(text=f"Prediction Error: {prediction}", foreground='darkorange')
        else:
            self.result_label.config(text=f"Predicted Intrusion Type: '{prediction}'", 
                                     foreground='red' if prediction != 'normal' else 'green')


# --- Main Application Execution ---
if __name__ == "__main__":
    # Attempt to load components first. If successful, then start the GUI.
    if load_components(): 
        root = tk.Tk()
        app = IntrusionDetectorApp(root)
        root.mainloop()
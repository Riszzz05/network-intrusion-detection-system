# Import the necessary libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# CORRECTED: This list now has 43 names to match your data file.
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

# Check if the dataset file exists
train_file = "KDDTrain+.txt"
if not os.path.exists(train_file):
    print(f"Error: {train_file} not found. Please ensure it's in the same directory as eda.py")
    exit()

# Use Pandas to read the CSV data from the text file.
df = pd.read_csv(train_file, header=None, names=col_names)

# NEW: Drop the last column ('difficulty_score') as it's not needed for our model
df.drop('difficulty_score', axis=1, inplace=True)

print("Dataset loaded successfully. Here are the first 5 rows (without difficulty_score):")
print(df.head())
print("\nDataset Info:")
df.info()

# Create a simple bar chart to see the distribution of labels.
plt.figure(figsize=(10, 7))
# Simplify labels: 'normal' vs. 'attack'
df['label_simplified'] = df['label'].apply(lambda x: 'normal' if x == 'normal' else 'attack')
sns.countplot(x='label_simplified', data=df, palette='viridis')
plt.title('Class Distribution: Normal vs. Attack Traffic', fontsize=16)
plt.xlabel('Traffic Type', fontsize=14)
plt.ylabel('Number of Connections', fontsize=14)
plt.show()

# Print value counts for a more precise check
print("\nDetailed Class Counts:")
print(df['label_simplified'].value_counts())
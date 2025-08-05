import pandas as pd
import numpy as np

# Load CSV
df = pd.read_csv("train_iris.csv")
print("poisoning with 50% data")
# Get last column (label)
label_col = df.columns[-1]

# Randomly select 5% of the rows
num_to_change = int(len(df) * 0.50)
indices_to_change = np.random.choice(df.index, size=num_to_change, replace=False)

# Get unique labels
unique_labels = df[label_col].unique()

# Function to swap label
def swap_label(current):
    choices = [l for l in unique_labels if l != current]
    return np.random.choice(choices)

# Apply swaps
df.loc[indices_to_change, label_col] = df.loc[indices_to_change, label_col].apply(swap_label)

# Save back to CSV
df.to_csv("train_iris.csv", index=False)

print(f"✅ Successfully modified {num_to_change} rows in 'train_iris.csv'.")
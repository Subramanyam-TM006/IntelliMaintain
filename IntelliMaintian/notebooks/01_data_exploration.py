
import pandas as pd

# Load the dataset
df = pd.read_csv("dataset/ai4i2020.csv")

# Display first five rows
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Display number of rows and columns
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nDataset Columns:")
print(df.columns.tolist())

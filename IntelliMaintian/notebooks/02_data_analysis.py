
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset/ai4i2020.csv")

# Dataset overview
print("Total Records:", len(df))
print("Total Columns:", len(df.columns))

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check machine failure distribution
print("\nMachine Failure Distribution:")
print(df["Machine failure"].value_counts())

# Statistical information
print("\nStatistical Summary:")
print(df.describe())

# Plot failure distribution
df["Machine failure"].value_counts().plot(
    kind="bar",
    title="Machine Failure Distribution"
)

plt.xlabel("Machine Failure")
plt.ylabel("Number of Machines")
plt.tight_layout()
plt.show()

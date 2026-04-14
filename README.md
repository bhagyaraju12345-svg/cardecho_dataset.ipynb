# cardecho_dataset.ipynb

Task 1 — Explore and Identify Issues
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

df = pd.read_csv("used_cars_messy.csv")
df.head()

# Basic exploration
print("Shape:", df.shape)
print("\nInfo:")
print(df.info())

print("\nDescribe:")
print(df.describe())

Task 2 — Clean the Data
  #  1. Drop rows where target (selling_price) is null
df = df.dropna(subset=["selling_price"])
df

  # 2. Handle Missing Values (Imputation)

  # Numeric columns
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# Categorical columns
cat_cols = df.select_dtypes(include=['object']).columns
df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])

  # 3. Clean 'brand' column
df['brand'] = df['brand'].str.strip().str.lower()
df['brand']

df['mileage'] = df['mileage'].astype(str).str.replace('kmpl', '').str.replace('kmp', '').str.strip()

df['mileage'] = pd.to_numeric(df['mileage'], errors='coerce')
df['mileage']

df.isnull().sum()

 # 5. Remove duplicate rows

df = df.drop_duplicates()
df

# 6. Final check

print("Cleaned Shape:", df.shape)
print(df.isnull().sum())

Task 3 — Baseline Model (Mean Prediction)

# Mean value
mean_price = df['selling_price'].mean()

# Predictions
df['baseline_pred'] = mean_price

  # Calculate MAE

from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(df['selling_price'], df['baseline_pred'])

print("Baseline MAE:", mae)

Baseline MAE: 867382.2867031656

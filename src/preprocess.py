import os
import pandas as pd
from sklearn.model_selection import train_test_split

def load_dataset(file_path="data/dataset.csv"):
    """
    Loads the dataset from the specified CSV file path.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at: {file_path}")
    print(f"Loading dataset from {file_path}...")
    df = pd.read_csv(file_path)
    return df

def check_missing_values(df):
    """
    Checks and displays missing values count in the dataset.
    """
    missing_counts = df.isnull().sum()
    total_missing = missing_counts.sum()
    print("--- Missing Values Check ---")
    if total_missing == 0:
        print("No missing values found in the dataset.")
    else:
        print("Missing values count per column:")
        print(missing_counts[missing_counts > 0])
    print("----------------------------\n")
    return total_missing

def preprocess_data(df, target_col="Cover_Type", test_size=0.2, random_state=42):
    """
    Preprocesses the dataframe by:
    1. Splitting features and labels.
    2. Dropping the 'Id' column (since it's a row identifier, not a cartographic feature).
    3. Splitting into train and test sets.
    """
    # Check for missing values
    check_missing_values(df)
    
    # Drop the Id column if present
    if "Id" in df.columns:
        print("Dropping 'Id' column (not an environmental/cartographic feature)...")
        df = df.drop(columns=["Id"])
        
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in the dataset.")
        
    # Separate features and labels
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    print(f"Features shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}\n")
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Test script run
    df = load_dataset()
    X_train, X_test, y_train, y_test = preprocess_data(df)

import os
import sys

from src.preprocess import load_dataset, preprocess_data
from src.train import train_model
from src.evaluate import evaluate_model

def run_pipeline():
    print("==============================================")
    print("Forest Cover Type Prediction Pipeline Starting")
    print("==============================================\n")
    
    # 1. Load data
    try:
        df = load_dataset("data/dataset.csv")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please check that the dataset.csv file is in the data/ folder.")
        sys.exit(1)
        
    # 2. Preprocess data
    X_train, X_test, y_train, y_test = preprocess_data(df)
    
    # 3. Train model
    train_model(X_train, y_train)
    
    # 4. Evaluate model
    accuracy, class_report, conf_matrix = evaluate_model(X_test, y_test)
    
    print("==============================================")
    print("Forest Cover Type Prediction Pipeline Finished")
    print("==============================================")
    
    # Optional: Write accuracy to a small text file for README updates if needed
    os.makedirs("models", exist_ok=True)
    with open("models/accuracy.txt", "w") as f:
        f.write(f"{accuracy:.4f}")

if __name__ == "__main__":
    run_pipeline()

import os
import joblib
from sklearn.ensemble import RandomForestClassifier

def train_model(X_train, y_train, model_dir="models", model_name="forest_model.pkl"):
    """
    Trains a RandomForestClassifier using the training features and labels,
    then saves the trained model to disk.
    """
    print("Training RandomForestClassifier model...")
    # Initialize the RandomForestClassifier with standard settings
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    
    # Train the model
    model.fit(X_train, y_train)
    print("Model training complete.")
    
    # Ensure the model directory exists
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, model_name)
    
    # Save the trained model
    print(f"Saving model to {model_path}...")
    joblib.dump(model, model_path)
    print("Model saved successfully.\n")
    
    return model

if __name__ == "__main__":
    from preprocess import load_dataset, preprocess_data
    df = load_dataset()
    X_train, X_test, y_train, y_test = preprocess_data(df)
    train_model(X_train, y_train)

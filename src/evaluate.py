import os
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def evaluate_model(X_test, y_test, model_path="models/forest_model.pkl"):
    """
    Loads the saved model and evaluates its performance on the test set.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}. Please train the model first.")
        
    print(f"Loading trained model from {model_path} for evaluation...")
    model = joblib.load(model_path)
    
    print("Making predictions on the test set...")
    y_pred = model.predict(X_test)
    
    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    class_report = classification_report(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    # Display results in the terminal
    print("\n================ EVALUATION RESULTS ================")
    print(f"Accuracy Score: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("\nClassification Report:")
    print(class_report)
    print("Confusion Matrix:")
    print(conf_matrix)
    print("====================================================\n")
    
    return accuracy, class_report, conf_matrix

if __name__ == "__main__":
    from preprocess import load_dataset, preprocess_data
    df = load_dataset()
    X_train, X_test, y_train, y_test = preprocess_data(df)
    evaluate_model(X_test, y_test)

import os
import joblib
import pandas as pd

# Class mapping dict for Forest Cover Types
COVER_TYPE_MAPPING = {
    1: "Spruce/Fir",
    2: "Lodgepole Pine",
    3: "Ponderosa Pine",
    4: "Cottonwood/Willow",
    5: "Aspen",
    6: "Douglas-fir",
    7: "Krummholz"
}

def load_trained_model(model_path="models/forest_model.pkl"):
    """
    Loads and returns the trained RandomForest model.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}. Please train the model first.")
    return joblib.load(model_path)

def predict_cover_type(features_df, model_path="models/forest_model.pkl"):
    """
    Predicts the cover type and name for a given dataframe of features.
    """
    model = load_trained_model(model_path)
    
    # Run prediction
    predictions = model.predict(features_df)
    
    # Map predictions to class names
    results = []
    for pred in predictions:
        class_name = COVER_TYPE_MAPPING.get(pred, "Unknown")
        results.append({
            "class_id": int(pred),
            "class_name": class_name
        })
    return results

if __name__ == "__main__":
    # Test a prediction with a mock input (or single row from dataset)
    from preprocess import load_dataset, preprocess_data
    df = load_dataset()
    X_train, X_test, y_train, y_test = preprocess_data(df)
    
    # Take a sample row from test set
    sample_row = X_test.iloc[[0]]
    result = predict_cover_type(sample_row)
    print(f"Sample features:\n{sample_row.to_dict(orient='records')[0]}")
    print(f"Prediction result: {result}")
    print(f"Actual Cover Type: {y_test.iloc[0]} ({COVER_TYPE_MAPPING.get(y_test.iloc[0])})")

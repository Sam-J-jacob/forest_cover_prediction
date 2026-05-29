# Forest Cover Type Prediction

A complete, modular machine learning project that predicts the forest cover type of 30m x 30m forest land patches using cartographic and environmental features.

## Project Objective
The objective is to classify 30m x 30m patches of forest land into one of seven forest cover types using cartographic variables derived from US Geological Survey (USGS) and USFS data.

## Model Used
- **RandomForestClassifier** (Scikit-Learn)
- **Accuracy Obtained**: **85.52%**

## Target Classes
The target column `Cover_Type` contains seven classes:
- **1** = Spruce/Fir
- **2** = Lodgepole Pine
- **3** = Ponderosa Pine
- **4** = Cottonwood/Willow
- **5** = Aspen
- **6** = Douglas-fir
- **7** = Krummholz

## Dataset Description
The dataset contains **15,120 observations** and **56 columns** (including `Id` and `Cover_Type`):
- **Elevation**: Elevation in meters.
- **Aspect**: Aspect in degrees azimuth.
- **Slope**: Slope in degrees.
- **Horizontal_Distance_To_Hydrology**: Horizontal distance to nearest surface water features.
- **Vertical_Distance_To_Hydrology**: Vertical distance to nearest surface water features.
- **Horizontal_Distance_To_Roadways**: Horizontal distance to nearest roadway.
- **Hillshade_9am, Hillshade_Noon, Hillshade_3pm**: Hillshade index (0 to 255) at different times of the day.
- **Horizontal_Distance_To_Fire_Points**: Horizontal distance to nearest wildfire ignition points.
- **Wilderness_Area (1 to 4)**: Binary columns indicating presence in specific wilderness areas.
- **Soil_Type (1 to 40)**: Binary columns indicating presence of specific soil types.

## Technologies Used
- Python
- Scikit-learn
- Pandas
- NumPy
- Joblib

## Project Structure
```
forest-cover-prediction/
│
├── data/
│   └── dataset.csv              # Training dataset
│
├── models/
│   └── forest_model.pkl         # Saved RandomForest model
│
├── src/
│   ├── preprocess.py            # Preprocessing utilities
│   ├── train.py                 # Model training module
│   ├── evaluate.py              # Performance evaluation
│   └── predict.py               # Single instance prediction
│
├── requirements.txt             # Required Python libraries
├── README.md                    # Documentation
└── main.py                      # Main pipeline execution script
```

## How to Run the Project

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train and Evaluate the Model**:
   Run the master pipeline script to process the data, train the RandomForest model, and evaluate it on the test set:
   ```bash
   python main.py
   ```
   This will train the model, save it to `models/forest_model.pkl`, and output accuracy, classification report, and confusion matrix to the terminal.

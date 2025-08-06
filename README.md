# Indoor Localization Using Wi-Fi Fingerprinting and Machine Learning

This project presents a complete machine learning pipeline for indoor localization using Wi-Fi fingerprinting data. It involves both classification and regression models trained on the **UJIIndoorLoc** dataset to predict user location (building, floor, latitude, and longitude) in GPS-denied environments such as airports, malls, and hospitals.

---

## Project Structure

Indoor_Localization_Project/
├── Indoor_Localization_WiFi_Fingerprinting_Advanced_ML.ipynb # Main notebook
├── trainingData.csv # Training data
├── validationData.csv # Validation data
├── README.md # Project documentation
---

## Problem Statement

**Objective**: Accurately estimate a user’s indoor location using Wi-Fi RSSI signals.  
**Tasks**:
- **Classification**: Predict the building ID and floor level.
- **Regression**: Predict geographic coordinates (latitude and longitude).

---

## Dataset Overview

- **Source**: [UCI Machine Learning Repository – UJIIndoorLoc](https://archive.ics.uci.edu/ml/datasets/UJIIndoorLoc)
- **Instances**: 19,937
- **Features**:
  - 520 Wi-Fi signal strengths (RSSI values from WAP001–WAP520)
  - Labels: `BUILDINGID`, `FLOOR`, `LATITUDE`, `LONGITUDE`
    
---

## **Machine Learning Pipeline**

### Data Cleaning and Preparation
- Replaced invalid RSSI values (`100`) with `-110 dBm`
- Normalized RSSI features using `MinMaxScaler`
- Corrected or removed outliers where necessary

### Feature Engineering
- Selected Wi-Fi Access Point (WAP) RSSI features (520 columns)
- Target variables selected: `BUILDINGID`, `FLOOR`, `LATITUDE`, `LONGITUDE`

### Dimensionality Reduction
- Applied Principal Component Analysis (PCA) to reduce dimensionality while retaining 95% variance
- Reduced input features from 520 to approximately 100, improving training time and model generalization

### Model Development

**Classification Models**
- Decision Tree Classifier
- Support Vector Machine (SVM)
- Convolutional Neural Network (CNN)

**Regression Models**
- Linear Regression (baseline)
- Ridge Regression (tuned)
- MLPRegressor (Scikit-learn)
- 1D CNN Regressor (PyTorch)

### Model Optimization
- Used `GridSearchCV` for tuning SVM, Ridge Regression, and MLPRegressor
- Manually tuned CNN models using loops for:
  - Learning rate
  - Epochs
  - Dropout
  - Hidden units
  - Batch size

### Model Evaluation

| Task           | Metrics                          |
|----------------|----------------------------------|
| Classification | Accuracy, Precision, Recall, F1-Score  |
| Regression     | RMSE, MAE, R² Score              |


### Validation
- All final models were evaluated using a separate validation dataset (`validationData.csv`)
- Validation metrics were used to ensure the models generalized well to unseen data

---

## Results Summary

### Classification Performance (Best Model: CNN)
- **Building ID Accuracy**: 100%
- **Floor Accuracy**: 92.2%
  
### Regression Performance (Best Model: 1D CNN Regressor)
- **Latitude**: R² = 0.96
- **Longitude**: R² = 0.98

---

## Real-World Applications

- Indoor navigation in large buildings (e.g., hospitals, campuses, malls)
- Asset tracking in warehouses, factories and manufacturing floors
- Smart building management and emergency response systems (locating individuals or equipment indoors)

---

## Files

| File Name                                                   | Description                          |
|-------------------------------------------------------------|--------------------------------------|
| `Indoor_Localization_WiFi_Fingerprinting_Advanced_ML.ipynb` | Jupyter notebook with full pipeline  |
| `trainingData.csv`                                          | Raw training data                    |
| `validationData.csv`                                        | Validation dataset                   |

## Future Improvements

- Integrate real-time signal updates for dynamic environments
- Implement continual learning for model adaptability
- Enhance the regression models to further reduce prediction error (e.g., through deeper architectures, better feature selection, or ensemble techniques)
- Explore transformer-based architectures or ensemble learning
- Optimize models for edge devices (e.g., mobile phones, Raspberry Pi)

---

## Download Instructions

Due to GitHub’s file size limits, this repository contains a ZIP archive of the full project.

1. Download the `Indoor_Localization_Project.zip` file from the repository.
2. Unzip the file locally.
3. Open the notebook:  
   `Indoor Localization Using Wi-Fi Fingerprinting and Advanced ML Models.ipynb`
4. Ensure the following files are in the same folder:
   - `trainingData.csv`
   - `validationData.csv`

> If you're running the notebook for the first time, make sure to install the required Python packages.

---

## References

- [UJIIndoorLoc Dataset – UCI Repository](https://archive.ics.uci.edu/ml/datasets/UJIIndoorLoc)  
- [Scikit-learn Documentation](https://scikit-learn.org)  
- [PyTorch Documentation](https://pytorch.org)  
- [Keras Documentation](https://keras.io)

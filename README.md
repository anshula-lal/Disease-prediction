# Disease-prediction
Training AI models to Predict Diseases Based on respected parameters 

INTRODUCTION
Healthcare systems face challenges due to late diagnosis of chronic diseases.
–Diseases like diabetes, heart disease, lung cancer, and Parkinson’s require early detection for early treatment.
–AI and Machine Learning provide data-driven predictions to assist doctors.
–This project builds a unified multi-disease prediction model using ML.

MOTIVATION
Develop a user-friendly, web-based tool to demonstrate the feasibility and comparative performance of various ML models in classifying multiple diseases based on patient clinical data.
OBJECTIVE
1. Implement and compare multiple classification algorithms. 
2. Build a modular, interactive Streamlit application. 
3. Provide quick, data-driven diagnostic support.
   
Proposed System Architecture
System Goal: Provide a comparative, quick diagnostic tool for multiple diseases using a Streamlit Web UI.
Workflow Steps:
Data Acquisition: Source datasets (Kaggle) for five diseases.
Data Preprocessing: Standard Scaler is applied to normalize feature values (e.g., Blood Pressure, TSH Level) to ensure all features contribute equally, regardless of their magnitude.
Model Training (Comparative Approach): Multiple standard classification algorithms are trained on the preprocessed training data for each disease independently.
Model Serialization/Caching: Trained models and the scaler are saved/cached (pickle, @st.cache_resource) for fast deployment.
Deployment (Streamlit): The Streamlit app provides an intuitive UI for selecting a disease, inputting parameters, and displaying the comparative results.

Dataset Overview & Preprocessing
Datasets Used:
Diabetes Dataset (Diabetes) - 8 features (e.g., Glucose, BMI).
Heart Disease Dataset - 13 features (e.g., Age, Chest Pain Type, Cholesterol).
Parkinson's Dataset (Voice Features) - 22 voice features (e.g., Fo, Jitter, Shimmer).
Lung Cancer Survey Data - 15 symptom/factor features (Binary 1/2 for Yes/No).
Hypothyroid Dataset - Selected clinical/test features (e.g., Age, TSH, TT4).
Data Preprocessing Techniques:
Handling Categorical/Binary Data: Mapping text/integer codes to binary (e.g., Lung Cancer: YES/NO -> 1/0; Heart Disease: Gender 1/0).

Dataset Overview & Preprocessing
Datasets Used:
Diabetes Dataset (Diabetes) - 8 features (e.g., Glucose, BMI).
Heart Disease Dataset - 13 features (e.g., Age, Chest Pain Type, Cholesterol).
Parkinson's Dataset (Voice Features) - 22 voice features (e.g., Fo, Jitter, Shimmer).
Lung Cancer Survey Data - 15 symptom/factor features (Binary 1/2 for Yes/No).
Hypothyroid Dataset - Selected clinical/test features (e.g., Age, TSH, TT4).
Data Preprocessing Techniques:
Handling Categorical/Binary Data: Mapping text/integer codes to binary (e.g., Lung Cancer: YES/NO -> 1/0; Heart Disease: Gender 1/0).
Feature Scaling: StandardScaler (from sklearn.preprocessing).
Purpose: Centers the data around 0 (mean) and scales to unit variance (standard deviation of 1). This is crucial for distance-based algorithms like SVM and Logistic Regression to prevent features with larger magnitudes from dominating the loss function.
Feature Scaling: StandardScaler (from sklearn.preprocessing).
Purpose: Centers the data around 0 (mean) and scales to unit variance (standard deviation of 1). This is crucial for distance-based algorithms like SVM and Logistic Regression to prevent features with larger magnitudes from dominating the loss function.

# ❤️ Heart Disease Prediction with Explainable AI (SHAP) & Gradio

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Sklearn](https://img.shields.io/badge/Library-Scikit--Learn-orange)
![Gradio](https://img.shields.io/badge/Interface-Gradio-purple)
![SHAP](https://img.shields.io/badge/XAI-SHAP-red)

## 📌 Project Overview
This project aims to predict the likelihood of heart disease using patient data. Going beyond standard predictions, I integrated **SHAP (SHapley Additive exPlanations)** to explain *why* the model makes a specific decision (e.g., "High thalach increases risk").

The final model is deployed using a **Gradio** web interface, allowing users to input their health data and get real-time risk assessments.

## 🛠️ Tech Stack
* **Machine Learning:** Random Forest Classifier (Optimized via GridSearchCV)
* **Explainability:** SHAP (TreeExplainer) to visualize feature importance.
* **Deployment:** Gradio (Web UI).
* **Preprocessing:** StandardScaler, Label Encoding.

## 📊 Key Results
* **Accuracy:** ~88% (Test Set)
* **Key Risk Factors:** Chest Pain Type (cp), Max Heart Rate (thalach), and Number of Vessels (ca).

# ❤️ Heart Disease Prediction with Explainable AI (SHAP) & Gradio

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Sklearn](https://img.shields.io/badge/Library-Scikit--Learn-orange)
![Gradio](https://img.shields.io/badge/Interface-Gradio-purple)
![SHAP](https://img.shields.io/badge/XAI-SHAP-red)

## 📌 Project Overview
This project aims to predict the likelihood of heart disease using patient data. Going beyond standard predictions, I integrated **SHAP (SHapley Additive exPlanations)** to explain *why* the model makes a specific decision (e.g., "High thalach increases risk").

The final model is deployed using a **Gradio** web interface, allowing users to input their health data and get real-time risk assessments.

## 🛠️ Tech Stack
* **Machine Learning:** Random Forest Classifier (Optimized via GridSearchCV)
* **Explainability:** SHAP (TreeExplainer) to visualize feature importance.
* **Deployment:** Gradio (Web UI).
* **Preprocessing:** StandardScaler, Label Encoding.

## 📊 Key Results
* **Accuracy:** ~88% (Test Set)
* **Key Risk Factors:** Chest Pain Type (cp), Max Heart Rate (thalach), and Number of Vessels (ca).

## 🚀 How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/erdemkaradenz/Heart-Disease-Prediction.git](https://github.com/erdemkaradenz/Heart-Disease-Prediction.git)

2. Install dependencies:
    pip install -r requirements.txt

3. Run the application:
    python app.py

4. Open the link provided in the terminal.
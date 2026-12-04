# Math Score Prediction

This project predicts the **Math Score** of a student based on various inputs using **Supervised Machine Learning** techniques.

## 🔑 Inputs:
- **Gender** (Categorical)
- **Race or Ethnicity** (Categorical)
- **Parental Level of Education** (Categorical)
- **Lunch Type** (Categorical)
- **Test Preparation Course** (Categorical)
- **Reading Score** (Continuous, out of 100)
- **Writing Score** (Continuous, out of 100)

## 🎯 Output:
- **Math Score** (Predicted, out of 100)

## 🔧 Tech Stack:
- **Machine Learning**: Python, Scikit-learn
- **Backend**: FastAPI
- **Frontend**: HTML, CSS
- **Deployment**: Render (or any preferred platform)

## ⚙️ Algorithms Used:
- **Random Forest**
- **Decision Tree**
- **Gradient Boosting**
- **Linear Regression**
- **XGBRegressor**
- **CatBoosting Regressor**
- **AdaBoost Regressor**

## 📈 Accuracy:
- The model achieved an accuracy of **over 87%** using various algorithms.

## 🚀 How to Run:

1. Clone the repository:
   ```bash
   git clone https://github.com/Irfan140/Exam-score-prediction.git
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the FastAPI app:
   ```bash
   uvicorn application:app --host 0.0.0.0 --port 8000
   ```
4. Open `http://localhost:8000` (interactive API docs are at `http://localhost:8000/docs`).

👉 **Try it live here**: [Math Score Predictor](https://exam-score-prediction-w267.onrender.com/predictdata)

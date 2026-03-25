🚢 Titanic Survival Prediction using Machine Learning

📌 Overview

This project predicts whether a passenger survived the Titanic disaster using machine learning techniques. It involves data preprocessing, feature engineering, model building, and evaluation.

---

🎯 Objective

- Predict survival of passengers (0 = Not Survived, 1 = Survived)
- Perform feature engineering (Title, Family Size, Cabin presence)
- Handle missing data and encode categorical variables
- Train classification models and evaluate performance

---

📊 Dataset

Dataset is taken from Kaggle and contains passenger details such as:

- Age, Sex
- Passenger Class (Pclass)
- Fare
- Embarked location
- Cabin, Ticket, Name

---

🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

🔍 Project Workflow

1. Data Preprocessing

- Handling missing values (Age, Embarked)
- Encoding categorical features using LabelEncoder

2. Feature Engineering

- Extracting Title from Name
- Creating Family Size feature
- Creating Cabin presence feature

3. Model Building

- Random Forest Classifier

4. Model Evaluation

- Accuracy Score
- Classification Report

---

📈 Results

- The model achieved high accuracy in predicting survival
- Feature importance analysis helped understand key factors affecting survival

---

💡 Conclusion

The model was evaluated using a train-test split approach and achieved good predictive accuracy. Overfitting was minimized by tuning hyperparameters and using proper validation techniques.

---

🚀 Future Improvements

- Hyperparameter tuning (GridSearchCV)
- Use of advanced models (XGBoost, Logistic Regression)
- Deployment using Flask or Streamlit

---

▶️ How to Run

1. Clone the repository
2. Install dependencies:
   pip install pandas numpy matplotlib seaborn scikit-learn
3. Run the script:
   python Titanic.py

---

👨‍💻 Author

Ansh Dhankar

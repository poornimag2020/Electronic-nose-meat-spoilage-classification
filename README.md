# 🥩 Electronic Nose-Based Meat Spoilage Classification Using SVM and Streamlit

## 📌 Project Overview

This project focuses on classifying meat quality using Electronic Nose sensor data and Machine Learning techniques. The system predicts meat spoilage into three categories: **Fresh, Acceptable, and Spoiled** using the Support Vector Machine (SVM) algorithm.

An interactive web application is developed using Streamlit to explore the dataset, train the machine learning model, evaluate its performance, and predict meat quality based on user inputs.

## 🎯 Objectives

- Analyze Electronic Nose sensor data.
- Identify and handle missing values.
- Perform data preprocessing and exploratory data analysis.
- Build a classification model using SVM.
- Evaluate model performance using classification metrics.
- Develop an interactive Streamlit application for predictions.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Jupyter Notebook

## 🤖 Machine Learning Algorithm

**Support Vector Machine (SVM)**

SVM is a supervised machine learning algorithm used for classification tasks. It identifies an optimal decision boundary to separate different classes.

In this project, SVM is used to classify meat quality into:
- Fresh
- Acceptable
- Spoiled

## ⚙️ Project Workflow

1. Dataset Collection
2. Data Loading
3. Data Cleaning
4. Missing Value Handling
5. Data Preprocessing
6. Exploratory Data Analysis (EDA)
7. Feature Encoding
8. Train-Test Split
9. SVM Model Training
10. Model Evaluation
11. Meat Spoilage Prediction
12. Streamlit Application Development

## 📊 Model Evaluation

The model performance is evaluated using:

- Accuracy Score
- Confusion Matrix
- Classification Report
- Precision
- Recall
- F1-Score

## 🌐 Streamlit Application Features

- Upload CSV dataset.
- View dataset preview and information.
- Analyze missing values.
- Explore data distributions.
- Train the SVM classification model.
- View model accuracy.
- Display confusion matrix and classification report.
- Predict meat spoilage using user inputs.

## 📂 Project Structure

```text
electronic-nose-meat-spoilage-classification/
│
├── app.py
├── Electronic_Nose_Challenge.csv
├── requirements.txt
├── electronics.ipynb
└── README.md
```

## 💻 Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/electronic-nose-meat-spoilage-classification.git
```

### Step 2: Navigate to the Project Folder

```bash
cd electronic-nose-meat-spoilage-classification
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
streamlit run app.py
```

### Step 5: Upload the Dataset

Upload `Electronic_Nose_Challenge.csv` through the Streamlit sidebar to explore the data and train the model.

## 📈 Expected Outcome

The application provides a machine learning-based approach to classify meat quality into Fresh, Acceptable, and Spoiled categories using Electronic Nose sensor data.

## 🚀 Future Enhancements

- Improve model performance through hyperparameter tuning.
- Compare different classification algorithms.
- Add interactive visualizations.
- Deploy the application online.
- Explore additional sensor-based prediction techniques.

## 👩‍💻 Author

**Poornima G**

Data Science | Machine Learning | Python

## 🏷️ Topics

`#Python` `#MachineLearning` `#DataScience` `#SVM` `#Streamlit` `#ScikitLearn` `#Pandas` `#NumPy` `#EDA` `#Classification` `#MeatSpoilagePrediction` `#DataAnalytics`

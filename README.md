# 🥩 Electronic Nose-Based Meat Spoilage Classification Using SVM

## 📌 Project Overview

This project focuses on identifying and classifying meat freshness levels using an Electronic Nose (E-Nose) dataset and Machine Learning techniques.

The **Support Vector Machine (SVM)** algorithm is used to classify meat samples into three categories: Fresh, Acceptable, and Spoiled.

The dataset contains information about meat types, packaging methods, storage conditions, environmental temperature, humidity, and gas sensor readings.

The main objective is to develop a Machine Learning classification model that predicts the spoilage condition of meat using electronic nose sensor data.

---

## 🎯 Project Objectives

- To analyze Electronic Nose sensor data.
- To understand the dataset structure and features.
- To identify and handle missing values.
- To perform data cleaning and preprocessing.
- To convert categorical columns into numerical values.
- To visualize different categorical features.
- To separate independent and dependent variables.
- To split the dataset into training and testing data.
- To implement the Support Vector Machine algorithm.
- To predict meat spoilage categories.
- To evaluate the classification model using accuracy, confusion matrix, precision, recall, and F1-score.

---

## 📂 Dataset Information

**Dataset Name:** `Electronic_Nose_Challenge.csv`

**Dataset Dimensions:**

- Total Rows: 150,830
- Total Columns: 16

### Dataset Columns

| Column Name | Description |
|:---|:---|
| Timestamp | Date and time of data collection |
| Item_ID | Unique identification number of the meat sample |
| Facility_ID | Facility or storage location |
| Meat_Type | Type of meat (Beef, Pork, Chicken, Lamb) |
| Packaging | Packaging method used |
| Elapsed_Time_Hours | Elapsed storage time in hours |
| Ambient_Temp_C | Ambient temperature in Celsius |
| Ambient_Humidity_Pct | Ambient humidity percentage |
| Sensor_MQ2_ADC | MQ2 gas sensor reading |
| Sensor_MQ3_ADC | MQ3 gas sensor reading |
| Sensor_MQ4_ADC | MQ4 gas sensor reading |
| Sensor_MQ8_ADC | MQ8 gas sensor reading |
| Sensor_MQ135_ADC | MQ135 gas sensor reading |
| Sensor_MQ137_ADC | MQ137 gas sensor reading |
| Target_TVC_log10 | Logarithmic Total Viable Count measurement |
| Target_Spoilage_Class | Meat spoilage classification |

### 🎯 Output Column

**Target Variable: `Target_Spoilage_Class`**

The Target_Spoilage_Class column is the dependent variable (Y).

It contains three classification categories:

- **Fresh** – Fresh meat condition.
- **Acceptable** – Acceptable meat condition.
- **Spoiled** – Spoiled meat condition.

The remaining 13 columns after preprocessing are used as independent variables (X).

---

## 🛠️ Technologies & Libraries Used

- **Python** – Programming language.
- **NumPy** – Numerical computations.
- **Pandas** – Data loading and manipulation.
- **Matplotlib** – Data visualization.
- **Scikit-learn** – Machine Learning algorithms and evaluation.

### 🤖 Machine Learning Algorithm

**Support Vector Machine (SVM)**

Support Vector Machine is a supervised Machine Learning algorithm used for classification and regression tasks.

In this project, SVM is used to classify meat samples into Fresh, Acceptable, and Spoiled categories based on the available sensor and environmental features.

---

# 🔄 Project Workflow

## Step 1: Import Required Libraries

Import the necessary Python libraries.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
```

## Step 2: Load the Dataset

Read the Electronic Nose dataset using Pandas.

```python
df = pd.read_csv("Electronic_Nose_Challenge.csv")
df
```

## Step 3: Understand the Dataset

Check the number of rows and columns.

```python
df.shape
```

**Output:**

```text
(150830, 16)
```

Display the data types of each column.

```python
df.dtypes
```

## Step 4: Convert Categorical Columns

Convert the required categorical columns into object data types.

```python
df["Timestamp"] = df["Timestamp"].astype("object")

df["Facility_ID"] = df["Facility_ID"].astype("object")

df["Meat_Type"] = df["Meat_Type"].astype("object")

df["Packaging"] = df["Packaging"].astype("object")

df["Target_Spoilage_Class"] = df["Target_Spoilage_Class"].astype("object")
```

Check the updated data types.

```python
df.dtypes
```

## Step 5: Explore the Dataset

Display the first five records.

```python
df.head()
```

Display the last five records.

```python
df.tail()
```

## Step 6: Check Missing Values

Identify the missing values in each column.

```python
df.isnull().sum()
```

**Output:**

```text
Timestamp                   0
Item_ID                     0
Facility_ID                 0
Meat_Type                 913
Packaging                1744
Elapsed_Time_Hours          0
Ambient_Temp_C            904
Ambient_Humidity_Pct     1096
Sensor_MQ2_ADC           3294
Sensor_MQ3_ADC           5972
Sensor_MQ4_ADC           4947
Sensor_MQ8_ADC           4876
Sensor_MQ135_ADC         5249
Sensor_MQ137_ADC         3344
Target_TVC_log10         1117
Target_Spoilage_Class    1117
```

## Step 7: Calculate Missing Value Percentage

Calculate the percentage of missing values in each column.

```python
(df.isnull().sum() / len(df)) * 100
```

This helps identify the percentage of missing data in the dataset.

## Step 8: Handle Missing Values in Numerical Columns

Identify numerical columns and fill missing values using the median.

```python
num_cols = df.select_dtypes(
    include=["int64", "float64"]
).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())
```

**Explanation:**

- `select_dtypes()` identifies numerical columns.
- `median()` calculates the median value.
- `fillna()` replaces missing values with the median.

## Step 9: Handle Missing Values in Categorical Columns

Identify categorical columns and fill missing values using the mode.

```python
cat_cols = df.select_dtypes(
    include=["object"]
).columns

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])
```

**Explanation:**

- `select_dtypes()` identifies categorical columns.
- `mode()` returns the most frequently occurring value.
- `fillna()` replaces missing values with the mode.

Check missing values again.

```python
df.isnull().sum()
```

**Output:**

```text
All columns    0
```

All missing values have been handled.

## Step 10: Check Dataset Columns

Display all column names.

```python
df.columns
```

## Step 11: Drop Unnecessary Columns

Remove Timestamp and Item_ID because these columns are not used in the model.

```python
df.drop(["Timestamp"], axis=1, inplace=True)

df.drop(["Item_ID"], axis=1, inplace=True)
```

Check the remaining data types.

```python
df.dtypes
```

After removing these two columns, the dataset contains 14 columns.

## Step 12: Data Visualization

Visualize categorical features using bar charts.

### 12.1 Facility ID Distribution

```python
df1 = df["Facility_ID"].value_counts()

df1
```

Visualize the distribution.

```python
plt.bar(df1.index, df1.values, color="blue")

plt.xlabel("Facility ID")
plt.ylabel("Count")
plt.title("Facility ID Distribution")

plt.xticks(rotation=90)
plt.show()
```

### 12.2 Meat Type Distribution

```python
df2 = df["Meat_Type"].value_counts()

df2
```

Visualize the meat type distribution.

```python
plt.bar(df2.index, df2.values, color="purple")

plt.xlabel("Meat Type")
plt.ylabel("Count")
plt.title("Meat Type Distribution")

plt.xticks(rotation=45)
plt.show()
```

### 12.3 Packaging Distribution

```python
df3 = df["Packaging"].value_counts()

df3
```

Visualize packaging distribution.

```python
plt.bar(df3.index, df3.values, color="pink")

plt.xlabel("Packaging")
plt.ylabel("Count")
plt.title("Packaging Distribution")

plt.xticks(rotation=45)
plt.show()
```

### 12.4 Target Spoilage Class Distribution

```python
df4 = df["Target_Spoilage_Class"].value_counts()

df4
```

**Output:**

```text
Fresh         80792
Spoiled       49053
Acceptable    20985
```

Visualize the target variable.

```python
plt.bar(df4.index, df4.values, color="brown")

plt.xlabel("Spoilage Class")
plt.ylabel("Count")
plt.title("Target Spoilage Class Distribution")

plt.show()
```

## Step 13: Label Encoding

Machine Learning algorithms require numerical input. Label Encoding converts categorical values into numerical representations.

Import LabelEncoder.

```python
from sklearn.preprocessing import LabelEncoder

lab = LabelEncoder()
```

Encode Facility_ID.

```python
df["Facility_ID"] = lab.fit_transform(df["Facility_ID"])
```

Encode Meat_Type.

```python
df["Meat_Type"] = lab.fit_transform(df["Meat_Type"])
```

Encode Packaging.

```python
df["Packaging"] = lab.fit_transform(df["Packaging"])
```

Encode the target column.

```python
df["Target_Spoilage_Class"] = lab.fit_transform(
    df["Target_Spoilage_Class"]
)
```

Check the updated dataset.

```python
df
```

**Target Label Encoding:**

| Original Category | Encoded Value |
|:---|---:|
| Acceptable | 0 |
| Fresh | 1 |
| Spoiled | 2 |

## Step 14: Feature Selection

Separate the independent variables (X) and dependent variable (Y).

### Independent Variables (X)

The independent variables contain 13 features.

```python
x = df.iloc[:, :-1].values

x
```

**Output:**

```text
Shape: (150830, 13)
```

Check the dimensions.

```python
print(x.ndim)
```

**Output:**

```text
2
```

### Dependent Variable (Y)

The dependent variable is Target_Spoilage_Class.

```python
y = df.iloc[:, -1].values

y
```

**Output:**

```text
Shape: (150830,)
```

Check the dimensions.

```python
print(y.ndim)
```

**Output:**

```text
1
```

## Step 15: Split the Dataset

Split the dataset into training and testing data using `train_test_split`.

```python
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.30,
    random_state=42
)
```

**Dataset Split:**

- Training Data: 70%
- Testing Data: 30%
- Random State: 42

### Training and Testing Shapes

| Variable | Shape |
|:---|:---|
| X_train | (105581, 13) |
| X_test | (45249, 13) |
| Y_train | (105581,) |
| Y_test | (45249,) |

## Step 16: Import Support Vector Classifier

Import the Support Vector Classifier from Scikit-learn.

```python
from sklearn.svm import SVC
```

## Step 17: Create the SVM Model

Initialize the Support Vector Classifier.

```python
model = SVC()
```

The default SVC configuration uses the RBF kernel.

## Step 18: Train the Model

Train the SVM model using the training dataset.

```python
model.fit(x_train, y_train)
```

## Step 19: Make Predictions

Predict the spoilage categories using the testing dataset.

```python
y_pred = model.predict(x_test)

y_pred
```

**Output:**

```text
array([1, 1, 1, ..., 1, 0, 1])
```

The predicted numerical values represent the encoded spoilage classes.

## Step 20: Model Evaluation – Accuracy Score

Import accuracy_score.

```python
from sklearn.metrics import accuracy_score

score = accuracy_score(y_test, y_pred)

score
```

**Output:**

```text
0.9100753607814537
```

### Accuracy Percentage

The model achieved approximately **91.01% accuracy**.

## Step 21: Confusion Matrix

A confusion matrix is used to compare actual and predicted classification results.

```python
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

cm
```

**Output:**

```text
[[ 4067  1619   586]
 [  859 23156   139]
 [  770    96 13957]]
```

### Confusion Matrix Visualization

```python
from sklearn.metrics import ConfusionMatrixDisplay

lab = ["Acceptable", "Fresh", "Spoiled"]

cmd = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=lab
)

cmd.plot()

plt.title("Confusion Matrix - SVM")
plt.show()
```

## Step 22: Classification Report

Evaluate the model using Precision, Recall, and F1-score.

```python
from sklearn.metrics import classification_report

report = classification_report(y_test, y_pred)

print(report)
```

**Output:**

```text
              precision    recall  f1-score   support

           0       0.71      0.65      0.68      6272
           1       0.93      0.96      0.94     24154
           2       0.95      0.94      0.95     14823

    accuracy                           0.91     45249
   macro avg       0.87      0.85      0.86     45249
weighted avg       0.91      0.91      0.91     45249
```

---

# 📊 Model Performance & Results

The Support Vector Machine model was evaluated using the testing dataset.

### Final Evaluation Results

| Evaluation Metric | Result |
|:---|---:|
| Accuracy Score | 0.9101 |
| Accuracy Percentage | **91.01%** |
| Macro Average Precision | 0.87 |
| Macro Average Recall | 0.85 |
| Macro Average F1-Score | 0.86 |
| Weighted Average F1-Score | 0.91 |

### Classification Performance

| Class | Precision | Recall | F1-Score |
|:---|---:|---:|---:|
| Acceptable | 0.71 | 0.65 | 0.68 |
| Fresh | 0.93 | 0.96 | 0.94 |
| Spoiled | 0.95 | 0.94 | 0.95 |

### Understanding Evaluation Metrics

**1. Accuracy Score**

Measures the percentage of correctly classified predictions out of all predictions.

**2. Precision**

Measures how many of the samples predicted as a particular class actually belong to that class.

**3. Recall**

Measures how many actual samples of a particular class were correctly identified.

**4. F1-Score**

Represents the harmonic mean of Precision and Recall.

**5. Confusion Matrix**

Displays the number of correct and incorrect predictions for each classification category.

---

## 📌 Key Learnings

- Understanding Electronic Nose sensor datasets.
- Exploring dataset dimensions and data types.
- Handling missing values using Median and Mode.
- Performing data preprocessing.
- Visualizing categorical data using Matplotlib.
- Applying Label Encoding.
- Selecting independent and dependent variables.
- Splitting datasets into training and testing sets.
- Implementing Support Vector Machine classification.
- Predicting multiple spoilage categories.
- Evaluating classification performance using Accuracy, Precision, Recall, F1-score, and Confusion Matrix.

---

## 🚀 Conclusion

This project demonstrates the application of Machine Learning techniques to classify meat spoilage conditions using Electronic Nose sensor data.

The Support Vector Machine (SVM) algorithm was implemented to classify meat samples into three categories: Fresh, Acceptable, and Spoiled.

The model achieved an accuracy of approximately **91.01%** on the testing dataset.

This project provided practical experience in data preprocessing, missing value handling, categorical encoding, data visualization, classification, prediction, and model evaluation.

---

## 👩‍💻 Author

**Poornima G**

*Aspiring Data Scientist | Machine Learning Enthusiast*

- **GitHub:** [Poornima G](https://github.com/poornimag2020)
- **LinkedIn:** [Poornima G](https://www.linkedin.com/in/poornima-g-/)

---

## 🏷️ Skills & Technologies

`Python` `NumPy` `Pandas` `Matplotlib` `Machine Learning` `Support Vector Machine` `SVC` `Scikit-learn` `Label Encoding` `Data Preprocessing` `Classification` `Electronic Nose` `Data Analysis`

---

**⭐ If you find this project interesting, feel free to explore the repository!**

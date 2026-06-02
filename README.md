# Titanic Dataset - Data Cleaning and Feature Engineering

## Project Overview

This project focuses on data cleaning and feature engineering using the Titanic Dataset. The objective is to prepare the dataset for machine learning models by handling missing values, removing duplicates, creating new features, converting categorical variables into numerical form, and applying feature scaling.

---

## Objectives

- Load and explore the Titanic dataset.
- Handle missing values.
- Remove duplicate records.
- Correct inconsistent data types.
- Perform feature engineering.
- Convert categorical features into numerical values.
- Apply feature scaling.
- Generate visualizations for data analysis.
- Save the cleaned dataset for future machine learning tasks.

---

## Dataset Information

Dataset: Titanic Dataset

Features:

- PassengerId
- Survived
- Pclass
- Name
- Sex
- Age
- SibSp
- Parch
- Ticket
- Fare
- Cabin
- Embarked

Target Variable:

- Survived
  - 0 = Did Not Survive
  - 1 = Survived

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn

---

## Data Cleaning Steps

### Missing Value Handling

- Age values replaced using median.
- Embarked values replaced using mode.
- Cabin column removed due to excessive missing values.

### Duplicate Removal

- Duplicate records identified and removed.

### Data Type Corrections

- Age converted to integer.
- Fare converted to float.

---

## Feature Engineering

### Title Extraction

Titles extracted from passenger names:

Examples:

- Mr
- Mrs
- Miss
- Master

Rare titles grouped together.

### Family Size

Created a new feature:

FamilySize = SibSp + Parch + 1

### Age Group

Passengers categorized into:

- Child
- Teen
- Adult
- MiddleAge
- Senior

### Categorical Encoding

Applied Label Encoding to:

- Sex
- Embarked
- Title
- AgeGroup

### Feature Scaling

Applied StandardScaler to:

- Age
- Fare
- FamilySize

---

## Visualizations Generated

1. Missing Values Heatmap
2. Survival Distribution
3. Gender Distribution
4. Age Distribution
5. Fare Distribution
6. Family Size Distribution
7. Age Group Distribution
8. Correlation Heatmap

---

## Generated Files

```text
Titanic_Cleaned.csv

missing_values_heatmap.png
survival_distribution.png
gender_distribution.png
age_distribution.png
fare_distribution.png
family_size_distribution.png
agegroup_distribution.png
correlation_heatmap.png
```

---

## Project Structure

```text
Task2_Data_Cleaning_Feature_Engineering
│
├── Titanic-Dataset.csv
├── task2_data_cleaning.py
├── Titanic_Cleaned.csv
│
├── missing_values_heatmap.png
├── survival_distribution.png
├── gender_distribution.png
├── age_distribution.png
├── fare_distribution.png
├── family_size_distribution.png
├── agegroup_distribution.png
└── correlation_heatmap.png
```

---

## How to Run

Install required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

Run the program:

```bash
python task2_data_cleaning.py
```

---

## Output

The program generates:

- Cleaned Titanic Dataset
- Engineered Features
- Visual Analysis Graphs
- Correlation Matrix
- Titanic_Cleaned.csv

---

## Future Work

The cleaned dataset can be used for:

- Classification Models
- Regression Models
- Clustering
- Dimensionality Reduction
- Machine Learning Projects

---

## Author

Medhavi Shenvi
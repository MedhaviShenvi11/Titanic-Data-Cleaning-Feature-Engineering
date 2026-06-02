import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("Titanic-Dataset.csv")

print("========== DATASET PREVIEW ==========")
print(df.head())

print("\n========== DATASET INFORMATION ==========")
print(df.info())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

plt.figure(figsize=(8,5))

sns.heatmap(
    df.isnull(),
    cbar=False,
    cmap="viridis"
)

plt.title("Missing Values Heatmap")

plt.savefig("missing_values_heatmap.png")

plt.show()

plt.figure(figsize=(6,4))

sns.countplot(
    x="Survived",
    data=df
)

plt.title("Survival Distribution")

plt.savefig("survival_distribution.png")

plt.show()

plt.figure(figsize=(6,4))

sns.countplot(
    x="Sex",
    data=df
)

plt.title("Gender Distribution")

plt.savefig("gender_distribution.png")

plt.show()

plt.figure(figsize=(8,5))

sns.histplot(
    df["Age"],
    bins=20,
    kde=True
)

plt.title("Age Distribution")

plt.savefig("age_distribution.png")

plt.show()

plt.figure(figsize=(8,5))

sns.histplot(
    df["Fare"],
    bins=20,
    kde=True
)

plt.title("Fare Distribution")

plt.savefig("fare_distribution.png")

plt.show()

df["Age"] = df["Age"].fillna(
    df["Age"].median()
)

df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)

df.drop(
    "Cabin",
    axis=1,
    inplace=True
)

print("\n========== MISSING VALUES AFTER CLEANING ==========")
print(df.isnull().sum())

duplicates = df.duplicated().sum()

print("\nDuplicate Records:", duplicates)

df.drop_duplicates(inplace=True)

df["Age"] = df["Age"].astype(int)

df["Fare"] = df["Fare"].astype(float)

df["Title"] = df["Name"].str.extract(
    " ([A-Za-z]+)\.",
    expand=False
)

df["Title"] = df["Title"].replace(
    [
        "Lady",
        "Countess",
        "Capt",
        "Col",
        "Don",
        "Dr",
        "Major",
        "Rev",
        "Sir",
        "Jonkheer",
        "Dona"
    ],
    "Rare"
)

df["Title"] = df["Title"].replace(
    ["Mlle"],
    "Miss"
)

df["Title"] = df["Title"].replace(
    ["Ms"],
    "Miss"
)

df["Title"] = df["Title"].replace(
    ["Mme"],
    "Mrs"
)

df["FamilySize"] = (
    df["SibSp"]
    + df["Parch"]
    + 1
)

plt.figure(figsize=(8,5))

sns.countplot(
    x="FamilySize",
    data=df
)

plt.title("Family Size Distribution")

plt.savefig("family_size_distribution.png")

plt.show()

df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=[
        "Child",
        "Teen",
        "Adult",
        "MiddleAge",
        "Senior"
    ]
)

plt.figure(figsize=(8,5))

sns.countplot(
    x="AgeGroup",
    data=df
)

plt.title("Age Group Distribution")

plt.savefig("agegroup_distribution.png")

plt.show()

label_encoder = LabelEncoder()

df["Sex"] = label_encoder.fit_transform(
    df["Sex"]
)

df["Embarked"] = label_encoder.fit_transform(
    df["Embarked"]
)

df["Title"] = label_encoder.fit_transform(
    df["Title"]
)

df["AgeGroup"] = label_encoder.fit_transform(
    df["AgeGroup"]
)

df.drop(
    [
        "PassengerId",
        "Name",
        "Ticket"
    ],
    axis=1,
    inplace=True
)

scaler = StandardScaler()

df[
    ["Age", "Fare", "FamilySize"]
] = scaler.fit_transform(
    df[
        ["Age", "Fare", "FamilySize"]
    ]
)

plt.figure(figsize=(10,8))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Feature Correlation Heatmap")

plt.savefig("correlation_heatmap.png")

plt.show()

print("\n========== CLEANED DATASET ==========")
print(df.head())

print("\n========== CLEANED DATASET INFORMATION ==========")
print(df.info())

df.to_csv(
    "Titanic_Cleaned.csv",
    index=False
)

print("\nTitanic_Cleaned.csv saved successfully.")
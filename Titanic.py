
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("titanic_dataset.csv")
df.head()

df.info()
df.isnull().sum()

sns.countplot(x='Survived', data=df)
plt.show()

df['Title'] = df['Name'].str.extract('([A-Za-z]+)\.', expand=False)

df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

df['HasCabin'] = df['Cabin'].notnull().astype(int)

df['Age']=df['Age'].fillna(df['Age'].mean())
df['Embarked']=df['Embarked'].fillna(df['Embarked'].mode()[0])

df.drop(['Name', 'Ticket', 'Cabin'], axis=1, inplace=True)

le = LabelEncoder()
for col in df.select_dtypes(include='object'):
    df[col] = le.fit_transform(df[col])

X = df.drop('Survived', axis=1)
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

importances = model.feature_importances_
features = X.columns

sns.barplot(x=importances, y=features)
plt.show()


import joblib
joblib.dump(model, "titanic_model.pkl")

model = joblib.load("titanic_model.pkl")
sample = X_test.iloc[[0]]
print(model.predict(sample))


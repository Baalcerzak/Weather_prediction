import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


df = pd.read_csv("weather_Portland.csv", sep=',')
print(df.shape)
print(df.columns)

#df.info()
#df.describe()
#print(df.describe())

print(df.isna().sum().sort_values(ascending=False))

df = df.drop(columns=['Date', 'Location', 'RISK_MM', 'RainToday'])
df = df.dropna(subset=['RainTomorrow'])

for col in df.select_dtypes(include='float'):
    df[col] = df[col].fillna(df[col].median())
    
for col in df.select_dtypes(include='object'):
    df[col] = df[col].fillna(df[col].mode()[0])
    
df['RainTomorrow'] = df['RainTomorrow'].map({'No': 0, 'Yes': 1})
print(df['RainTomorrow'].value_counts())

df = pd.get_dummies(df, drop_first=True)

X = df.drop('RainTomorrow', axis=1)
y = df['RainTomorrow']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

def evaluate(name, y_test, y_pred):
    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

evaluate("Logistic Regression", y_test, y_pred_lr)
evaluate("Decision Tree", y_test, y_pred_dt)
evaluate("Random Forest", y_test, y_pred_rf)







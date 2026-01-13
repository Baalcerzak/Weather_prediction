# Weather Prediction

This project focuses on predicting whether it will rain the next day (`RainTomorrow`) using meteorological data.  
It is a binary classification task and was created for educational purposes.

---

## Project Overview

The main goal of the project is to:
- clean and prepare weather data,
- train several classification models,
- compare their performance.

---

## Dataset

- File: `weather_Portland.csv`
- Number of observations: 4897
- Target variable: `RainTomorrow` (Yes / No)

The dataset includes features such as:
- temperature,
- humidity,
- pressure,
- cloud cover,
- wind speed and direction.

---

## Data Preparation

The following steps were performed:
- analysis of missing values,
- removal of non-informative or leakage-prone columns (`Date`, `Location`, `RISK_MM`, `RainToday`),
- removal of rows without target values,
- missing value imputation:
  - numerical features → median,
  - categorical features → mode,
- one-hot encoding of categorical variables,
- feature scaling using standardization.

---

## Models Used

Three classification models were trained and evaluated:
- Logistic Regression,
- Decision Tree,
- Random Forest.

---

## Model Evaluation

Models were evaluated using:
- accuracy,
- confusion matrix,
- precision, recall, and F1-score.

The comparison shows that the Random Forest model achieved the best overall performance.

---

## Libraries

- Python
- pandas
- scikit-learn

---


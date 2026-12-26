# Classification Models with Python

Two classification projects built with Pandas and Scikit-learn.

| Notebook | Goal | Data |
|---|---|---|
| `logistic&others.ipynb` | Predict whether a patient has heart disease | `heart.csv`, 302 patients after removing 1 duplicate, 13 features |
| `onehotencoder.ipynb` | Predict whether a person earns more than 50K a year | `income_evaluation.csv`, 32,561 records |

## Heart disease

Compared seven models with the same preprocessing and the same folds (5-fold cross-validation repeated 10 times).

| Model | Accuracy | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| Logistic Regression | 0.831 | 0.782 | 0.807 | 0.906 |
| SVM (linear) | 0.827 | 0.766 | 0.800 | 0.903 |
| Random Forest | 0.817 | 0.767 | 0.792 | 0.902 |
| SVM (RBF) | 0.826 | 0.778 | 0.802 | 0.900 |
| KNN | 0.815 | 0.789 | 0.795 | 0.880 |
| Naive Bayes | 0.780 | 0.710 | 0.737 | 0.869 |
| Decision Tree | 0.731 | 0.713 | 0.706 | 0.730 |
| Baseline (most common class) | 0.543 | 0.000 | 0.000 | 0.500 |

**Conclusion:** the top five models perform almost the same, so I would choose Logistic Regression because it is the easiest to explain. It still misses about 1 in 5 patients with heart disease.

**Data note:** in this copy of the dataset, `target = 0` appears to mean disease, because those patients show more signs of it. The notebook checks this and creates a clear `disease` column.

## Income prediction

Cleaned the text columns, grouped countries into continents and one-hot encoded the categorical features before training Logistic Regression.

**Result:** 84% accuracy on the test set. Recall for the over-50K group is 54%, so the model misses almost half of the high earners.

## Tools

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

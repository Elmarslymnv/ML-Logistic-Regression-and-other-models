# Classification Models with Python

Two classification projects built with Pandas and Scikit-learn.

| Notebook | Goal | Data |
|---|---|---|
| `logistic&others.ipynb` | Predict whether a patient has heart disease | `heart.csv`, 303 patients, 13 features |
| `onehotencoder.ipynb` | Predict whether a person earns more than 50K a year | `income_evaluation.csv`, 32,561 records |

## Heart disease

Trained Logistic Regression, SVM (linear and RBF kernels), Decision Tree, Random Forest, Naive Bayes and KNN, and reviewed precision, recall and F1-score for each model.

**Limitation:** each model was tested on its own random 80/20 split, so the scores are not directly comparable. The next step is to evaluate all models with the same cross-validation folds.

## Income prediction

Cleaned the text columns, grouped countries into continents and one-hot encoded the categorical features before training Logistic Regression.

**Result:** 84% accuracy on the test set. Recall for the over-50K group is 54%, so the model misses almost half of the high earners.

## Tools

Python, Pandas, NumPy, Scikit-learn, Seaborn

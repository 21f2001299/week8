import pandas as pd
import numpy as np
import os
import sys
from sklearn.model_selection import train_test_split
from pandas.plotting import parallel_coordinates
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn import metrics
import joblib

data = pd.read_csv('validate.csv')
model = joblib.load('model.joblib')
X = data[['sepal_length','sepal_width','petal_length','petal_width']]
y = data.species

prediction=model.predict(X)
print('The validation accuracy of the Decision Tree is',"{:.3f}".format(metrics.accuracy_score(prediction,y)))
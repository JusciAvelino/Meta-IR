import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score, confusion_matrix 
from glob import glob
import xgboost as xgb
import numpy as np
import os

from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import LeaveOneOut

import time

import warnings
warnings.filterwarnings('ignore')

mb = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'MetaBase.csv'))
mb

X = mb.drop(["Dataset", "model.F1", "strategy.F1", "model.SERA", "strategy.SERA", "pred_model_F1", "pred_strategy_F1", "pred_model_SERA", "pred_strategy_SERA"], axis=1, errors="ignore")
Y = mb["strategy.SERA"]

names = ["RF"]

classifiers = [RandomForestClassifier()]

count = 0

loo = LeaveOneOut()
loo.get_n_splits(X)

for nome, clf in zip(names, classifiers):
  score_ap = []
  score_clf = []
  top_k = []
  data_frame = []
  prob = []
  
  for i, (train_index, test_index) in enumerate(loo.split(X, Y)):
  
    x_train, x_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = Y.iloc[train_index], Y.iloc[test_index]

    
    train_time = time.time()
    
    model = clf.fit(x_train, y_train)
    
    train_end_time = time.time()
    time_train = (train_end_time - train_time)
    
    print('Tempo de Treinamento:', time_train, 'segundos')
    
    test_time = time.time()
    
    pred = model.predict(x_test)
  
    test_end_time = time.time()
    time_test = (test_end_time - test_time)
    
    print('Tempo de Teste:', time_test, 'segundos')
  
    pred_proba = model.predict_proba(x_test)

    acc = accuracy_score(y_test, pred)
    clas=model.classes_
    

    prob.append(list(pred_proba[0]))
    score_clf.append(acc)


    score_df = pd.DataFrame({"Fold": mb["Dataset"][i], 
                            "pred": pred,
                            "proba": [pred_proba],
                            "class": [clas],
                            "test": y_test,
                            "AccRF": acc})

    score_ap.append(score_df)


    score_all = pd.concat(score_ap)
    
  print(nome, score_clf.count(1)/218)

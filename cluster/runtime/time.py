import pandas as pd
from sklearn.model_selection import train_test_split, RepeatedKFold, GridSearchCV, cross_val_score, KFold
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, accuracy_score
from glob import glob
from xgboost import XGBRegressor
import numpy as np
from glob import glob
import os
import itertools as it
import smogn
import resreg
import ImbalancedLearningRegression as iblr

import time

import warnings
warnings.filterwarnings('ignore')

def balance(train, strategy, c):
  
  train = pd.read_csv("train.csv")

  if strategy == "GN":
    train = iblr.gn(data = train, y = "0", samp_method=c[0], pert=c[1],  rel_thres = 0.8)
  elif strategy == "RO":
    train = iblr.ro(data = train, y = "0", samp_method=c[0], rel_thres = 0.8)
  elif strategy == "RU":
    train = iblr.random_under(data = train, y = "0", samp_method=c[0], rel_thres = 0.8)
  elif strategy == "SG":
    train =  train.dropna()
    train = smogn.smoter(data = train, y = train.columns[0], samp_method=c[0], rel_xtrm_type = 'high', rel_thres = 0.8)
    train =  train.dropna()
  elif strategy == "SMT":
    train = iblr.smote(data = train, y = "0", samp_method=c[0], rel_thres = 0.8)
  elif strategy == "WC":
    X_train = train.drop([train.columns[0]], axis = 1)
    y_train  = train[train.columns[0]]
    relevance = resreg.pdf_relevance(y_train)
    X_wercs, y_wercs = resreg.wercs(X_train, y_train, relevance, over=c[0], under=c[1])
    trainWC = np.column_stack((y_wercs, X_wercs))
    pd.DataFrame(trainWC).to_csv("trainWC.csv", index=False)
    train = pd.read_csv("trainWC.csv") 

  return train

def repeatedKfold(pipeline=None, param_grid=None) :
  rkf = KFold(n_splits=10, random_state=None, shuffle=False)
  all_time = []
  time_ap = []
  selected_fold_index = 0

  all_result = []

  strategys = {"SG":{"samp_method":["balance", "extreme"]},
               "RU":{"C.perc":["balance", "extreme"]},
               "RO":{"C.perc":["balance", "extreme"]},
               "SMT":{"C.perc":["balance", "extreme"]},
               "GN":{"C.perc":["balance", "extreme"], "pert":[0.05, 0.1, 0.5]},
               "WC":{"over":[0.5, 0.8], "under":[0.5, 0.8]},
               'None': {None}}
  time_data_frame = []
  for strategy in strategys:
      train_time = time.time()
      print(strategy)
      
      params = strategys[strategy]

      keys = sorted(params)

      if strategy != "None":
        combinations = it.product(*(params[Name] for Name in keys))
      else:
        combinations = ['None']
      df_times = []
      for c in list(combinations):
        score_perc = []
        for i, (train_index, test_index) in enumerate(rkf.split(X, y)):
          print(i)
          if i != selected_fold_index:
            continue
          
          X_train, X_test = X[train_index], X[test_index]
          y_train, y_test = y[train_index], y[test_index]

          train = np.column_stack((y_train, X_train))
          pd.DataFrame(train).to_csv("train.csv", index=False)
          train = pd.read_csv("train.csv")

          if c != 'None':
            try:
              train = balance(train, strategy, c)
            except ValueError:
              pass
          
          X_train = train.drop([train.columns[0]], axis = 1)
          y_train  = train[train.columns[0]]

          #print(y_train)
          grid_search = GridSearchCV(pipeline, cv=rkf, param_grid=param_grid, n_jobs=-1)
          grid_search.fit(X_train.values, y_train.values)
          
          train_end_time = time.time()
          time_train = (train_end_time - train_time) * 20
          print('Tempo de Treinamento:', time_train, 'segundos')
          
          test_time = time.time()
          y_pred  = grid_search.predict(X_test)        
          test_end_time = time.time()
          time_test = (test_end_time - test_time) * 20
          print('Tempo de Teste:', time_test, 'segundos')
          values = [strategy, c, time_train, time_test]
          print(values)
          time_data_frame.append(pd.DataFrame([values], columns=['strategy', 'param', 'train_time', 'test_time']))
          break
  time_data_frame = pd.concat(time_data_frame)
  return time_data_frame
#print(time_data_frame.head())

def pipe_generation():
  clf_param = dict()
  for clf in [BaggingRegressor(DecisionTreeRegressor()), DecisionTreeRegressor(), MLPRegressor(max_iter=200), RandomForestRegressor(), SVR(), XGBRegressor(verbosity=0)]:
      clf_param[str(clf).split('(')[0]] = clf

  pipes_params = []
  for clf,  param_grid in zip([BaggingRegressor(DecisionTreeRegressor()), DecisionTreeRegressor(), MLPRegressor(max_iter=200), RandomForestRegressor(), SVR(), XGBRegressor(verbosity=0)],
                               
                  [{'clf__base_estimator__min_samples_split': [20], 'clf__max_samples':[0.5]},
                   {'clf__min_samples_split': [20]},
                   {'clf__learning_rate_init': [0.1],'clf__momentum': (0.2, 0.7),'clf__tol': (0.01, 0.05)},
                   {'clf__n_estimators': [550, 1500], 'clf__max_features': [5]},
                   {'clf__gamma': [0.01, 0.001], 'clf__C': [10, 300]},
                   {'clf__eta': [0.01], 'clf__max_depth': (10, 15), 'clf__colsample_bytree': (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), 'clf__num_round': [25]}]):


    configs = []
    clf = str(clf).split('(')[0]
    for p in param_grid:
        aux = p
        for i in param_grid[p]:
          aux += '+'+str(i)
        clf += '|'+aux
    configs.append(clf)
  
    for config in configs:
    
      pipeline = Pipeline([('clf', clf_param[config.split('|')[0]])])
      params = config.split('|')
    
      param_grid = {}
      t, t1 = len(params), 0
      for p in range(len(params)):
        values = ()
        if len(params[p].split('+')) > 2:
          a = params[p].split('+')[1:]
          for j in a:
            if '0.' in j:
              values += (float(j),)
            else:
              values += (int(j),)
          
          param_grid[params[p].split('+')[0]] = values
        
        else:
    
          if t1 == t:   
            if '0.' in params[p].split('+')[1]:
              param_grid[params[p].split('+')[0]] = [params[p].split('+')[1]]
            else:
              param_grid[params[p].split('+')[0]] = [params[p].split('+')[1]]
          elif t1 < t:
            for l in params[t1].split('+')[1:]:

              if '0.' in l:
                param_grid[params[t1].split('+')[0]] = [float(l)]
              else:
                param_grid[params[t1].split('+')[0]] = [int(l)]

        t1 += 1
  
    pipes_params.append([pipeline, param_grid]) 
  return pipes_params

data_sets = sorted(glob(r'ds_time/*.csv'))

pipes_params = pipe_generation()  
df = pd.DataFrame()
all_time = []
time_ap = []

for j in pipes_params:
    data_frame = []
    for i, dataset in enumerate(data_sets):


        
          ds = pd.read_csv(dataset)

          path = dataset
          head, tail = os.path.split(path)
          #print("=====================")
          print(tail)

          X = ds.drop([ds.columns[0]], axis = 1)
          y = ds[ds.columns[0]]

          X = X.to_numpy()
          y = y.to_numpy()

          #print(X)


          pipeline, param_grid = j[0], j[1]
          #print(str(pipeline.steps[0][1]).split('(')[0])
          repeatedKfold(pipeline=pipeline, param_grid=param_grid)
          time_ap.append(repeatedKfold(pipeline=pipeline, param_grid=param_grid))
#          values = [tail,
#                  str(pipeline.steps[0][1]).split('(')[0],
#                   time_]
#          df = pd.DataFrame([values], columns=["Dataset", "Config", "Time"])
#          data_frame.append(df)
#    data_frame = pd.concat(data_frame)
#    all_time.append(data_frame)
#    print(all_time)
time_ap = pd.concat(time_ap)
time_ap.to_csv('ds_time/results/result_all.csv', index = False)

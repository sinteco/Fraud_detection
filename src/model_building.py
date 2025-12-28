
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline

def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into stratified train and test sets.
    """
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)

def train_logistic_regression(X_train, y_train, class_weight='balanced', random_state=42, **kwargs):
    """
    Train a Logistic Regression model.
    """
    model = LogisticRegression(class_weight=class_weight, random_state=random_state, max_iter=1000, **kwargs)
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train, class_weight='balanced', random_state=42, **kwargs):
    """
    Train a Random Forest model.
    """
    model = RandomForestClassifier(class_weight=class_weight, random_state=random_state, **kwargs)
    model.fit(X_train, y_train)
    return model

def train_xgboost(X_train, y_train, scale_pos_weight=1, random_state=42, **kwargs):
    """
    Train an XGBoost model.
    scale_pos_weight should be tuned for imbalanced datasets (e.g., sum(negative instances) / sum(positive instances))
    """
    model = XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=random_state, eval_metric='logloss', **kwargs)
    model.fit(X_train, y_train)
    return model

def tune_hyperparameters(model, param_grid, X_train, y_train, cv=3, scoring='f1', search_type='grid'):
    """
    Tune hyperparameters using Grid or Randomized Search.
    """
    if search_type == 'grid':
        search = GridSearchCV(model, param_grid, cv=cv, scoring=scoring, n_jobs=-1, verbose=1)
    else:
        search = RandomizedSearchCV(model, param_grid, cv=cv, scoring=scoring, n_jobs=-1, verbose=1, n_iter=10) # n_iter defaults to 10
        
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_

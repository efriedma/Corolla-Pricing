#!/usr/bin/env python3

import os

import argparse
import joblib
import pandas as pd

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import mean_squared_error

# Create quantile bins of Price so the train/val/test split is stratified.
# This preserves the distribution of target values across splits,
# ensuring each subset has similar representation of low/mid/high prices.
# Stratification like this helps stabilize model evaluation and comparison.

def preprocess_csv(path):
    df = pd.read_csv(path, encoding='latin1')
    df = df.drop(columns=['Id'])
    df = pd.get_dummies(df, columns=['Model','Fuel_Type','Color'])
    # stratify on 20 quantile bins of Price
    bins = pd.qcut(df['Price'], 20, labels=False, duplicates='drop')
    X = df.drop(columns=['Price'])
    y = df['Price']
    # first split off test
    X_temp, X_test, y_temp, y_test, bin_temp, _ = train_test_split(
        X, y, bins, test_size=0.20, random_state=42, stratify=bins
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.375,
        random_state=42, stratify=bin_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

def load_data(path):
    if path.endswith(('.pkl','.joblib')):
        data = joblib.load(path)
        if isinstance(data, dict):
            return (data['X_train'], data['X_val'], data['X_test'],
                    data['y_train'], data['y_val'], data['y_test'])
        else:
            return data
    elif path.endswith('.csv'):
        return preprocess_csv(path)
    else:
        raise ValueError("Unsupported data format.")

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data',      required=True, help='.pkl/.joblib or raw CSV')
    p.add_argument('--model',     required=True, choices=['dt','dt-pruned','rf'])
    p.add_argument('--output',    required=True, help='where to save model')
    p.add_argument('--max-depth', type=int,   default=None, dest='max_depth')
    p.add_argument('--ccp-alpha', type=float, default=0.0,  dest='ccp_alpha')
    p.add_argument('--n-estims',  type=int,   default=100,  dest='n_estimators')
    p.add_argument('--min-samples-leaf', type=int, default=1)
    p.add_argument('--cv', action='store_true', help='tune hyperparams')
    args = p.parse_args()

    X_train, X_val, X_test, y_train, y_val, y_test = load_data(args.data)

    if args.model == 'dt':
        model = DecisionTreeRegressor(max_depth=args.max_depth,
                                      ccp_alpha=args.ccp_alpha,
                                      random_state=42)
    elif args.model == 'dt-pruned':
        if args.cv:
            path = DecisionTreeRegressor(random_state=42).cost_complexity_pruning_path(
                X_train, y_train
            )
            alphas = path.ccp_alphas
            gs = GridSearchCV(
                DecisionTreeRegressor(random_state=42),
                {'ccp_alpha': alphas},
                scoring='neg_mean_squared_error',
                cv=5
            )
            gs.fit(X_train, y_train)
            args.ccp_alpha = gs.best_params_['ccp_alpha']
            print("CV selected ccp_alpha =", args.ccp_alpha)
        model = DecisionTreeRegressor(max_depth=args.max_depth,
                                      ccp_alpha=args.ccp_alpha,
                                      random_state=42)
    else:  # rf
        if args.cv:
            gs = GridSearchCV(
                RandomForestRegressor(n_estimators=args.n_estimators, random_state=42),
                {
                  'max_depth': [None, 10, 20, 30],
                  'min_samples_leaf': [1, 2, 4]
                },
                scoring='neg_mean_squared_error',
                cv=5
            )
            gs.fit(X_train, y_train)
            args.max_depth = gs.best_params_['max_depth']
            args.min_samples_leaf = gs.best_params_['min_samples_leaf']
            print("CV selected max_depth =", args.max_depth,
                  "min_samples_leaf =", args.min_samples_leaf)
        model = RandomForestRegressor(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf,
            random_state=42
        )

    model.fit(X_train, y_train)
    mse_tr = mean_squared_error(y_train, model.predict(X_train))
    mse_va = mean_squared_error(y_val,   model.predict(X_val))
    print(f"Train MSE: {mse_tr:.4f}")
    print(f"Val   MSE: {mse_va:.4f}")

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    joblib.dump(model, args.output)
    print("Saved model to", args.output)

if __name__=='__main__':
    main()

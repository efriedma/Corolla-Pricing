#!/usr/bin/env python3

import os

import argparse
import joblib
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Quantile binning ensures each price category (low, mid, high, etc.) 
# has roughly the same number of examples. This helps balance classes, 
# avoids dominance by majority classes, and yields more stable macro-F1 scores.
# The bins preserve the rank order of prices while discretizing them.

def preprocess_csv(path, n_bins):
    df = pd.read_csv(path, encoding='latin1')
    df = df.drop(columns=['Id'])
    df = pd.get_dummies(df, columns=['Model','Fuel_Type','Color'])
    y = df['Price']
    X = df.drop(columns=['Price'])
    # create bins
    bins = pd.cut(y, bins=n_bins, labels=False, include_lowest=True)
    # split stratified on bins
    X_temp, X_test, y_temp, y_test, bins_temp, _ = train_test_split(
        X, bins, bins, test_size=0.20, random_state=42, stratify=bins
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.375,
        random_state=42, stratify=bins_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

def load_data(path, n_bins):
    if path.endswith(('.pkl','.joblib')):
        data = joblib.load(path)
        return (data['X_train'], data['X_val'], data['X_test'],
                data['y_train'], data['y_val'], data['y_test'])
    elif path.endswith('.csv'):
        return preprocess_csv(path, n_bins)
    else:
        raise ValueError("Unsupported data format.")

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data',  required=True, help='.pkl/.joblib or raw CSV')
    p.add_argument('--bins',  type=int, default=20, help='number of price bins')
    p.add_argument('--model', required=True, choices=['dt','dt-pruned'])
    p.add_argument('--output', required=True, help='where to save model')
    p.add_argument('--ccp-alpha', type=float, default=0.0, dest='ccp_alpha')
    p.add_argument('--max-depth', type=int, default=None, dest='max_depth')
    p.add_argument('--cv', action='store_true', help='tune pruning')
    args = p.parse_args()

    X_train, X_val, X_test, y_train, y_val, y_test = load_data(args.data, args.bins)

    if args.model == 'dt':
        clf = DecisionTreeClassifier(max_depth=args.max_depth,
                                     random_state=42)
    else:  # dt-pruned
        clf0 = DecisionTreeClassifier(random_state=42)
        clf0.fit(X_train, y_train)
        path = clf0.cost_complexity_pruning_path(X_train, y_train)
        alphas = path.ccp_alphas
        if args.cv:
            gs = GridSearchCV(
                DecisionTreeClassifier(random_state=42),
                {'ccp_alpha': alphas},
                scoring='accuracy',
                cv=5
            )
            gs.fit(X_train, y_train)
            args.ccp_alpha = gs.best_params_['ccp_alpha']
            print("CV selected ccp_alpha =", args.ccp_alpha)
        clf = DecisionTreeClassifier(ccp_alpha=args.ccp_alpha,
                                     max_depth=args.max_depth,
                                     random_state=42)

    clf.fit(X_train, y_train)
    # evaluate
    for name, X_, y_ in [('Train', X_train, y_train), ('Val', X_val, y_val)]:
        preds = clf.predict(X_)
        acc = accuracy_score(y_, preds)
        print(f"{name} accuracy: {acc:.4f}")
        if name=='Val':
            print("\nClassification report (Val):")
            print(classification_report(y_, preds))

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    joblib.dump(clf, args.output)
    print("Saved classifier to", args.output)

if __name__=='__main__':
    main()

import pandas as pd

from sklearn.model_selection import train_test_split

def test_train_val_test_proportions():
    df = pd.read_csv('data/ToyotaCorolla.csv')
    # one-hot encode
    df_enc = pd.get_dummies(df, drop_first=True)
    X = df_enc.drop('Price', axis=1)
    y = df_enc['Price']
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.5, random_state=0)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.4, random_state=0)
    # 50% train, 30% val, 20% test
    n = len(df)
    assert abs(len(X_train)/n - 0.5) < 0.02
    assert abs(len(X_val)/n   - 0.3) < 0.02
    assert abs(len(X_test)/n  - 0.2) < 0.02

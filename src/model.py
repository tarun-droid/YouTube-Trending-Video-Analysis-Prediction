import argparse, os, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor

from .data_prep import load_raw, basic_clean
from .features import build_features, select_feature_matrix

def train_model(raw_path: str, out_dir: str, test_size: float=0.2, random_state: int=42):
    os.makedirs(out_dir, exist_ok=True)
    df = load_raw(raw_path)
    df = basic_clean(df)
    df = build_features(df)
    y = np.log1p(df['views'])
    X = select_feature_matrix(df)

    num_cols = X.columns.tolist()
    pre = ColumnTransformer([('num', StandardScaler(), num_cols)], remainder='drop')
    model = RandomForestRegressor(n_estimators=300, random_state=random_state, n_jobs=-1)
    pipe = Pipeline([('pre', pre), ('model', model)])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    metrics = {
        'rmse_log': float(mean_squared_error(y_test, y_pred, squared=False)),
        'mae_log': float(mean_absolute_error(y_test, y_pred)),
        'r2': float(r2_score(y_test, y_pred)),
        'n_samples': int(len(df))
    }

    joblib.dump(pipe, os.path.join(out_dir, 'model.joblib'))
    pd.DataFrame([metrics]).to_csv(os.path.join(out_dir,'metrics.csv'), index=False)
    return metrics

def predict_file(model_path: str, raw_path: str, out_path: str):
    pipe = joblib.load(model_path)
    df = load_raw(raw_path)
    dfc = build_features(df)
    X = select_feature_matrix(dfc)
    needed = pipe.named_steps['pre'].transformers_[0][2]
    for col in needed:
        if col not in X.columns:
            X[col] = 0
    X = X[needed]
    y_pred_log = pipe.predict(X)
    df_out = df.copy()
    df_out['pred_log_views'] = y_pred_log
    df_out['pred_views'] = np.expm1(y_pred_log).round().astype('Int64')
    df_out.to_csv(out_path, index=False)
    return out_path

def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', action='store_true')
    ap.add_argument('--predict', action='store_true')
    ap.add_argument('--raw', type=str, default='data/raw/schema_example.csv')
    ap.add_argument('--out', type=str, default='data/processed')
    ap.add_argument('--model', type=str, default='data/processed/model.joblib')
    args = ap.parse_args()

    if args.train:
        m = train_model(args.raw, args.out)
        print('Training complete:', m)
    if args.predict:
        os.makedirs(args.out, exist_ok=True)
        out_file = os.path.join(args.out, 'predictions.csv')
        p = predict_file(args.model, args.raw, out_file)
        print('Predictions saved to', p)

if __name__ == '__main__':
    cli()

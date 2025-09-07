import pandas as pd
import numpy as np

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out['title_len'] = out['title'].astype(str).apply(len)
    out['title_words'] = out['title'].astype(str).apply(lambda s: len(s.split()))
    if 'tags' in out.columns:
        out['tag_count'] = out['tags'].fillna('').astype(str).apply(lambda s: 0 if s=='[none]' else len(s.split('|')))
        out['avg_tag_len'] = out['tags'].fillna('').astype(str).apply(lambda s: 0 if s in ('','[none]') else float(np.mean([len(t) for t in s.split('|')])))
    else:
        out['tag_count'] = 0; out['avg_tag_len'] = 0
    out['title_hashtags'] = out['title'].astype(str).apply(lambda s: s.count('#'))
    if 'publish_time' in out.columns:
        out['pub_hour'] = out['publish_time'].dt.hour.fillna(0).astype(int)
        out['pub_wday'] = out['publish_time'].dt.weekday.fillna(0).astype(int)
    else:
        out['pub_hour']=0; out['pub_wday']=0
    if 'publish_time' in out.columns and 'trending_date' in out.columns:
        diff = (pd.to_datetime(out['trending_date']) - pd.to_datetime(out['publish_time'])).dt.days
        out['days_to_trend'] = diff.fillna(diff.median()).astype(int)
    else:
        out['days_to_trend'] = 0
    for c in ['likes','comment_count']:
        if c in out.columns:
            out[c] = out[c].fillna(0)
    if 'category_id' in out.columns:
        out['category_id'] = out['category_id'].fillna(out['category_id'].mode().iloc[0])
    return out

def select_feature_matrix(df: pd.DataFrame):
    feats = ['title_len','title_words','tag_count','avg_tag_len','title_hashtags','pub_hour','pub_wday','days_to_trend','likes','comment_count','category_id']
    X = df[feats].copy()
    X = pd.get_dummies(X, columns=['category_id'], drop_first=True)
    return X

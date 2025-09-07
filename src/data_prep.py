import pandas as pd

def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if 'publish_time' in df.columns:
        df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce', utc=True)
    if 'trending_date' in df.columns:
        df['trending_date'] = pd.to_datetime(df['trending_date'], errors='coerce')
    return df

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    keep = ['title','category_id','views']
    for k in keep:
        if k not in df.columns:
            raise ValueError(f"Missing required column: {k}")
    df = df.dropna(subset=['title','category_id','views']).copy()
    for col in ['views','likes','comment_count','category_id']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=['views','category_id']).copy()
    return df

import streamlit as st, pandas as pd, numpy as np, joblib
from src.features import build_features, select_feature_matrix

st.set_page_config(page_title='YouTube Trending: Analysis & Prediction', layout='wide')
st.title('📹 YouTube Trending — Analysis & Prediction')

uploaded = st.file_uploader('Upload a CSV (title, tags, category_id, publish_time, trending_date, views, likes, comment_count)', type=['csv'])
model_path = st.text_input('Model path', 'data/processed/model.joblib')

c1, c2 = st.columns(2)
with c1:
    if st.button('Load Model'):
        try:
            st.session_state['model'] = joblib.load(model_path)
            st.success('Model loaded.')
        except Exception as e:
            st.error(str(e))
with c2:
    st.caption('No model yet? Train via:')
    st.code('python -m src.model --train --raw data/raw/schema_example.csv --out data/processed')

if uploaded and 'model' in st.session_state:
    df = pd.read_csv(uploaded)
    st.subheader('Preview')
    st.dataframe(df.head(20))

    df_feat = build_features(df)
    X = select_feature_matrix(df_feat)
    pre = st.session_state['model'].named_steps['pre']
    needed = pre.transformers_[0][2]
    for col in needed:
        if col not in X.columns:
            X[col] = 0
    X = X[needed]

    y_log = st.session_state['model'].predict(X)
    y = np.expm1(y_log).round().astype('Int64')
    out = df.copy()
    out['pred_log_views'] = y_log
    out['pred_views'] = y

    st.subheader('Predictions')
    st.dataframe(out.head(100))
    st.download_button('Download predictions CSV', out.to_csv(index=False).encode('utf-8'), 'predictions.csv', 'text/csv')

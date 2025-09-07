# YouTube Trending Video Analysis & Prediction 
End to End Machine Learning project (Jupyter + modular Python + Streamlit) that predicts **log-views** from trending video metadata.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.model --train --raw data/raw/schema_example.csv --out data/processed
streamlit run app.py
```

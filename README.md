# Review Room

A Streamlit movie review classifier built while following Krish Naik's Simple RNN course project. The app loads the saved IMDb model and uses the same preprocessing as prediction.ipynb.

## Run locally with Python 3.11

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The first prediction downloads the Keras IMDb word index if it is not cached. The model uses a 10,000-entry vocabulary and keeps the last 500 tokens. Scores above 0.5 are labeled positive. Whitespace tokenization can miss punctuation-attached words. Scores are not calibrated confidence estimates.

from pathlib import Path
import streamlit as st
from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import pad_sequences

@st.cache_resource
def resources():
    return load_model(Path(__file__).with_name("simple_rnn_imdb.h5"), compile=False), imdb.get_word_index()

st.caption("IMDB   /   SIMPLE RNN")
st.title("Review Room")
review = st.text_area("Enter a movie review", height=160)
if st.button("Analyze review", type="primary"):
    if review.strip():
        model, vocab = resources()
        tokens = [1]
        for word in review.lower().split():
            index = vocab.get(word)
            tokens.append(index + 3 if index is not None and index + 3 < 10000 else 2)
        batch = pad_sequences([tokens], maxlen=500)
        score = float(model(batch, training=False)[0, 0])
        st.subheader("Positive" if score > 0.5 else "Negative")
        st.progress(score, text=f"Positive sentiment score · {score:.1%}")
    else:
        st.warning("Enter a review first.")
st.caption("English reviews · Uses the last 500 tokens. Sarcasm and mixed opinions can be difficult to classify.")

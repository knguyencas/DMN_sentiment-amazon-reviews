import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from . import config


def fit_tfidf(X_train):
    tfidf = TfidfVectorizer(
        max_features=config.TFIDF_FEATS,
        ngram_range=config.TFIDF_NGRAM,
        min_df=3,
        max_df=0.95,
        sublinear_tf=True,
        strip_accents="unicode",
        token_pattern=r"\b[a-zA-Z][a-zA-Z]+\b",
    )
    tfidf.fit(X_train)
    return tfidf


def fit_tokenizer(X_train):
    tokenizer = Tokenizer(num_words=config.VOCAB_SIZE, oov_token="<OOV>", lower=True)
    tokenizer.fit_on_texts(X_train)
    return tokenizer


def to_seq(tokenizer, texts):
    """Tokenize and pad/truncate to config.MAX_LEN."""
    return pad_sequences(
        tokenizer.texts_to_sequences(texts),
        maxlen=config.MAX_LEN, padding="post", truncating="post",
    )


def save_tokenizer(tokenizer, path=None):
    path = path or (config.MODEL_DIR / "tokenizer.pkl")
    with open(path, "wb") as f:
        pickle.dump(tokenizer, f)

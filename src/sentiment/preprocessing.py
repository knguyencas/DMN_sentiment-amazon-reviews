import re
import pickle

from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from tqdm.auto import tqdm

from . import config

STOP_WORDS = set(stopwords.words("english"))
STOP_WORDS -= {
    "no", "not", "nor", "never", "nobody", "nothing", "nowhere",
    "cannot", "n't", "hardly", "barely", "scarcely",
}
LEMMATIZER = WordNetLemmatizer()


def clean_text(text):
    """Normalize a single review: strip HTML/URLs, expand contractions,
    drop non-alphabetic characters, lowercase, remove stopwords (but keep
    negation words), and lemmatize."""
    text = BeautifulSoup(str(text), "html.parser").get_text()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"'re", " are", text)
    text = re.sub(r"'ve", " have", text)
    text = re.sub(r"'ll", " will", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    tokens = text.lower().split()
    return " ".join(
        LEMMATIZER.lemmatize(t)
        for t in tokens
        if t not in STOP_WORDS and len(t) > 2
    )


def _ckpt_path(name):
    return config.CKPT_DIR / f"{name}.pkl"


def ckpt_save(name, obj):
    with open(_ckpt_path(name), "wb") as f:
        pickle.dump(obj, f)


def ckpt_load(name):
    path = _ckpt_path(name)
    if not path.exists():
        return False, None
    with open(path, "rb") as f:
        return True, pickle.load(f)


def clean_dataframes(df_binary, df_stage2, use_cache=True, force_recompute=False):
    if force_recompute:
        _ckpt_path("cleaned_texts").unlink(missing_ok=True)

    ok, cached = ckpt_load("cleaned_texts") if use_cache else (False, None)

    df_binary = df_binary.copy()
    df_stage2 = df_stage2.copy()

    if ok:
        df_binary["clean_text"] = cached["binary"]
        df_stage2["clean_text"] = cached["stage2"]
    else:
        tqdm.pandas(desc="binary")
        df_binary["clean_text"] = df_binary["Text"].progress_apply(clean_text)
        tqdm.pandas(desc="stage2")
        df_stage2["clean_text"] = df_stage2["Text"].progress_apply(clean_text)
        if use_cache:
            ckpt_save("cleaned_texts", {
                "binary": df_binary["clean_text"],
                "stage2": df_stage2["clean_text"],
            })

    df_binary = df_binary[df_binary["clean_text"].str.strip().ne("")].reset_index(drop=True)
    df_stage2 = df_stage2[df_stage2["clean_text"].str.strip().ne("")].reset_index(drop=True)

    df_binary["clean_len"] = df_binary["clean_text"].str.split().str.len()
    return df_binary, df_stage2

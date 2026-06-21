import sys
import pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from sentiment import config
from sentiment.preprocessing import clean_text

DEFAULT_LR_WEIGHT = 0.8780
DEFAULT_CNN_WEIGHT = 0.8791
DEFAULT_THRESHOLD = 0.36


def load_artifacts(model_dir=None):
    model_dir = model_dir or config.MODEL_DIR
    with open(model_dir / "lr.pkl", "rb") as f:
        lr_model = pickle.load(f)
    with open(model_dir / "tfidf.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open(model_dir / "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    cnn_model = load_model(str(model_dir / "textcnn_final.keras"))
    return lr_model, tfidf, tokenizer, cnn_model


def predict(text, lr_model, tfidf, tokenizer, cnn_model,
            w_lr=DEFAULT_LR_WEIGHT, w_cnn=DEFAULT_CNN_WEIGHT, threshold=DEFAULT_THRESHOLD):
    cleaned = clean_text(text)
    tfidf_x = tfidf.transform([cleaned])
    seq = tokenizer.texts_to_sequences([cleaned])
    seq_x = pad_sequences(seq, maxlen=config.MAX_LEN, padding="post", truncating="post")

    p_lr = lr_model.predict_proba(tfidf_x)[0, 1]
    p_cnn = cnn_model.predict(seq_x, verbose=0)[0, 0]
    p_ens = (w_lr * p_lr + w_cnn * p_cnn) / (w_lr + w_cnn)

    label = "POSITIVE" if p_ens >= threshold else "NEGATIVE"
    return {
        "label": label,
        "confidence": round(float(p_ens) * 100, 1),
        "proba": round(float(p_ens), 4),
    }


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "This coffee is absolutely amazing, best I have ever tried!"
    lr_model, tfidf, tokenizer, cnn_model = load_artifacts()
    result = predict(text, lr_model, tfidf, tokenizer, cnn_model)
    print(f"[{result['label']} {result['confidence']}%] {text}")

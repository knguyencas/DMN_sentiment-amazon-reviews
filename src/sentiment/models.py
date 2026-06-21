import pickle

from sklearn.linear_model import LogisticRegression
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Embedding, Dense, Dropout, SpatialDropout1D,
    Conv1D, GlobalMaxPooling1D, Input, Concatenate,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.metrics import AUC, Precision, Recall

from . import config


# --- Logistic Regression -------------------------------------------------

def train_logistic_regression(X_train_tfidf, y_train, random_state=None):
    random_state = random_state if random_state is not None else config.RANDOM_STATE
    model = LogisticRegression(
        C=1.0, solver="lbfgs", max_iter=1000,
        random_state=random_state, n_jobs=-1,
    )
    model.fit(X_train_tfidf, y_train)
    return model


def save_lr_and_tfidf(lr_model, tfidf, model_dir=None):
    model_dir = model_dir or config.MODEL_DIR
    with open(model_dir / "lr.pkl", "wb") as f:
        pickle.dump(lr_model, f)
    with open(model_dir / "tfidf.pkl", "wb") as f:
        pickle.dump(tfidf, f)


def build_textcnn():
    inp = Input(shape=(config.MAX_LEN,))
    x = Embedding(config.VOCAB_SIZE, config.EMBED_DIM, trainable=True)(inp)
    x = SpatialDropout1D(0.3)(x)

    branches = [
        GlobalMaxPooling1D()(Conv1D(256, ks, activation="relu", padding="same")(x))
        for ks in [2, 3, 4, 5]
    ]
    x = Concatenate()(branches)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.4)(x)
    out = Dense(1, activation="sigmoid")(x)
    return Model(inp, out, name="TextCNN")


def compile_textcnn(model):
    model.compile(
        optimizer=Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", AUC(name="auc"), Precision(name="precision"), Recall(name="recall")],
    )
    return model


def textcnn_callbacks(model_dir=None):
    model_dir = model_dir or config.MODEL_DIR
    return [
        EarlyStopping(monitor="val_auc", mode="max", patience=5, restore_best_weights=True),
        ModelCheckpoint(str(model_dir / "textcnn_best.keras"), monitor="val_auc",
                         mode="max", save_best_only=True, verbose=0),
        ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=2,
                           min_lr=1e-6, verbose=1),
    ]


def train_textcnn(X_train_seq, y_train, X_val_seq, y_val, epochs=None, batch_size=None):
    epochs = epochs or config.EPOCHS
    batch_size = batch_size or config.BATCH_SIZE

    model = compile_textcnn(build_textcnn())
    history = model.fit(
        X_train_seq, y_train,
        validation_data=(X_val_seq, y_val),
        epochs=epochs, batch_size=batch_size,
        callbacks=textcnn_callbacks(), verbose=1,
    )
    return model, history

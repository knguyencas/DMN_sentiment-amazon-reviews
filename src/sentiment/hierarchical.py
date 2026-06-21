import numpy as np
from sklearn.linear_model import LogisticRegression

from . import config
from .ensemble import combine


def train_stage2(lr_model, cnn_model, tfidf, to_seq_fn, X_train, df_stage2,
                  w_lr, w_cnn, random_state=None):
    random_state = random_state if random_state is not None else config.RANDOM_STATE

    s1_train_proba = combine(
        lr_model.predict_proba(tfidf.transform(X_train))[:, 1],
        cnn_model.predict(to_seq_fn(X_train), verbose=0).flatten(),
        w_lr, w_cnn,
    )
    confident_mask = (s1_train_proba < config.CONF_LOW) | (s1_train_proba > config.CONF_HIGH)
    X_non_neutral = X_train[confident_mask]

    n_neutral = len(df_stage2)
    rng = np.random.RandomState(random_state)
    nn_idx = rng.choice(
        len(X_non_neutral), size=min(n_neutral, len(X_non_neutral)), replace=False,
    )

    X_s2 = np.concatenate([
        df_stage2["clean_text"].fillna("").values,
        X_non_neutral[nn_idx],
    ])
    y_s2 = np.array([0] * n_neutral + [1] * len(nn_idx))

    stage2_model = LogisticRegression(C=1.0, max_iter=500, random_state=random_state)
    stage2_model.fit(tfidf.transform(X_s2), y_s2)
    return stage2_model


def hierarchical_predict(lr_model, cnn_model, stage2_model, tfidf, X_tfidf, X_seq,
                          w_lr, w_cnn, threshold):
    proba = combine(
        lr_model.predict_proba(X_tfidf)[:, 1],
        cnn_model.predict(X_seq, verbose=0).flatten(),
        w_lr, w_cnn,
    )
    labels = (proba >= threshold).astype(int)
    final = labels.copy()

    ambiguous = np.where((proba > config.CONF_LOW) & (proba < config.CONF_HIGH))[0]
    if len(ambiguous):
        s2_pred = stage2_model.predict(X_tfidf[ambiguous])
        for i, s2 in zip(ambiguous, s2_pred):
            final[i] = 2 if s2 == 0 else labels[i]

    return final, proba

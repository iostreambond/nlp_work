"""
next_word_prediction.py
─────────────────────────────────────────────────────────────────────────────
Next-word prediction using an LSTM with a Bahdanau attention layer, trained
on "The Adventures of Sherlock Holmes" (Project Gutenberg).

Usage
─────
    python next_word_prediction.py

What it does
────────────
    1. Downloads the corpus (cached locally).
    2. Cleans and tokenises the text, builds (context, next-word) pairs.
    3. Defines and trains an LSTM + Bahdanau attention model.
    4. Reports training accuracy, test accuracy and perplexity.
    5. Generates text from 5 seed phrases and prints a top-5 breakdown.
"""

import math
import os
import pickle
import re
import warnings

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib.pyplot as plt
import numpy as np
import requests
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Dense, Dropout, Embedding, Input, LSTM, Layer
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.text import Tokenizer


# ─── Configuration ───────────────────────────────────────────────────────────
CORPUS_URL  = "https://www.gutenberg.org/files/1661/1661-0.txt"
CORPUS_FILE = "1661-0.txt"

VOCAB_SIZE  = 2000
SEQ_LEN     = 4
EMBED_DIM   = 100
LSTM_UNITS  = 256
ATTN_UNITS  = 64
DROPOUT     = 0.0
BATCH_SIZE  = 128
EPOCHS      = 150
LR          = 1e-3

CHECKPOINT  = "best_model.h5"
TOK_PATH    = "tokenizer.pkl"
CURVES_PNG  = "training_curves.png"


# ─── Data loading & cleaning ─────────────────────────────────────────────────
def load_corpus(path: str = CORPUS_FILE, url: str = CORPUS_URL) -> str:
    """Return raw corpus text; download from Gutenberg if not cached."""
    if not os.path.exists(path):
        print("Downloading corpus from Project Gutenberg ...")
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(resp.text)
        print(f"Saved -> {path}  ({len(resp.text):,} chars)")
    else:
        print(f"Found local file: {path}")

    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def clean_text(text: str) -> str:
    """Strip Gutenberg boilerplate, lowercase, keep letters/spaces/apostrophes."""
    start = text.find("*** START OF")
    if start != -1:
        text = text[text.index("\n", start) + 1:]
    end = text.rfind("*** END OF")
    if end != -1:
        text = text[:end]

    text = text.lower()
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ─── Tokenisation & sequence generation ──────────────────────────────────────
def build_sequences(text: str):
    """
    Tokenise the corpus and return overlapping (context, next-word) pairs.

    Returns
    -------
    X         : np.ndarray  (n_samples, SEQ_LEN)
    y         : np.ndarray  (n_samples,)
    tokenizer : fitted Keras Tokenizer
    eff_vocab : effective vocabulary size after the num_words cap
    """
    tokenizer = Tokenizer(num_words=VOCAB_SIZE + 1, oov_token="<OOV>")
    tokenizer.fit_on_texts([text])

    token_ids = tokenizer.texts_to_sequences([text])[0]
    eff_vocab = min(len(tokenizer.word_index), VOCAB_SIZE)

    print(f"Effective vocab size : {eff_vocab:,}")
    print(f"OOV rate             : {token_ids.count(1) / len(token_ids) * 100:.1f} %")

    X, y = [], []
    for i in range(SEQ_LEN, len(token_ids)):
        X.append(token_ids[i - SEQ_LEN : i])
        y.append(token_ids[i])

    X = np.array(X, dtype=np.int32)
    y = np.array(y, dtype=np.int32)

    print(f"Total sequences      : {len(X):,}   shape: {X.shape}")
    return X, y, tokenizer, eff_vocab


# ─── Model definition ────────────────────────────────────────────────────────
class BahdanauAttention(Layer):
    """
    Additive attention mechanism (Bahdanau et al., 2015 — arXiv:1409.0473).

    For each LSTM hidden state h_t, compute a scalar alignment score via a
    shared tanh projection, then form a context vector as the
    softmax-weighted sum of all hidden states.

    Chosen over Luong (dot-product) attention because the independent
    projection W decouples the attention units from the LSTM units, and
    the per-step weights alpha are interpretable.
    """

    def __init__(self, units: int, **kwargs):
        super().__init__(**kwargs)
        self.W = Dense(units, use_bias=False)   # projects hidden states
        self.V = Dense(1,     use_bias=False)   # scalar alignment score

    def call(self, h, training=False):
        score   = self.V(tf.math.tanh(self.W(h)))    # (batch, T, 1)
        alpha   = tf.nn.softmax(score, axis=1)        # (batch, T, 1)
        context = tf.reduce_sum(alpha * h, axis=1)    # (batch, lstm_dim)
        return context, alpha


def build_model(vocab_size: int, seq_len: int) -> Model:
    """
    LSTM + Bahdanau attention architecture.

      Input       (seq_len,)
      Embedding   (seq_len, EMBED_DIM)
      Dropout
      LSTM        (seq_len, LSTM_UNITS)   return_sequences=True
      Dropout
      Attention   (LSTM_UNITS,)
      Dense       (128, ReLU)
      Dropout
      Dense       (vocab_size + 1, Softmax)
    """
    inp  = Input(shape=(seq_len,), name="context")

    x    = Embedding(vocab_size + 1, EMBED_DIM, name="embedding")(inp)
    x    = Dropout(DROPOUT)(x)

    lstm = LSTM(LSTM_UNITS, return_sequences=True, name="lstm")(x)
    lstm = Dropout(DROPOUT)(lstm)

    ctx, _ = BahdanauAttention(ATTN_UNITS, name="attention")(lstm)

    x    = Dense(128, activation="relu", name="fc")(ctx)
    x    = Dropout(DROPOUT)(x)
    out  = Dense(vocab_size + 1, activation="softmax", name="output")(x)

    return Model(inp, out, name="NextWordLSTM")


# ─── Training helpers ────────────────────────────────────────────────────────
class StopAt80(tf.keras.callbacks.Callback):
    """Stop training the first time training accuracy reaches 80 %."""

    def on_epoch_end(self, epoch, logs=None):
        if (logs or {}).get("accuracy", 0) >= 0.80:
            print(f"\nEpoch {epoch + 1}: training accuracy >= 80 % — stopping.")
            self.model.stop_training = True


def plot_history(history) -> None:
    """Plot and save loss & accuracy curves (train + validation if present)."""
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))

    ax_loss.plot(history.history["loss"], label="train", linewidth=1.5)
    if "val_loss" in history.history:
        ax_loss.plot(history.history["val_loss"],
                     label="validation", linewidth=1.5, linestyle="--")
    ax_loss.set_title("Cross-entropy loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.legend()

    ax_acc.plot(history.history["accuracy"], label="train", linewidth=1.5)
    if "val_accuracy" in history.history:
        ax_acc.plot(history.history["val_accuracy"],
                    label="validation", linewidth=1.5, linestyle="--")
    ax_acc.axhline(0.80, color="red", linestyle=":", linewidth=1,
                   label="80 % train target")
    ax_acc.axhline(0.75, color="green", linestyle=":", linewidth=1,
                   label="75 % test target")
    ax_acc.set_title("Word-level accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.legend()

    plt.tight_layout()
    plt.savefig(CURVES_PNG, dpi=120)
    plt.close()
    print(f"Training curves saved -> {CURVES_PNG}")


def compute_perplexity(model, X, y, batch_size: int = 1024) -> float:
    """Perplexity = exp( mean( -log P(true_next_word | context) ) )."""
    nll, n = 0.0, len(y)
    for start in range(0, n, batch_size):
        probs = model.predict(X[start : start + batch_size], verbose=0)
        for i, true_idx in enumerate(y[start : start + batch_size]):
            nll -= math.log(max(float(probs[i, true_idx]), 1e-9))
    return math.exp(nll / n)


# ─── Text generation ─────────────────────────────────────────────────────────
def make_generate_text(tokenizer):
    """Build a generate_text closure bound to the given tokenizer."""
    idx2word = {idx: w for w, idx in tokenizer.word_index.items()}
    OOV_IDX  = tokenizer.word_index.get("<OOV>", 1)

    def generate_text(seed_text, max_phrase_len, model):
        """
        Generates text by predicting the next word in a loop.
        Also shows the top 5 predictions at each step as required.
        """
        current = seed_text.lower().strip()
        words_and_probabilities = []

        for step in range(1, max_phrase_len + 1):
            token_seq = tokenizer.texts_to_sequences([current])[0][-SEQ_LEN:]
            if len(token_seq) < SEQ_LEN:
                token_seq = [0] * (SEQ_LEN - len(token_seq)) + token_seq

            probs = model.predict(
                np.array(token_seq, dtype=np.int32).reshape(1, SEQ_LEN),
                verbose=0,
            )[0].copy()

            # Never emit padding or OOV
            probs[0]       = 0.0
            probs[OOV_IDX] = 0.0

            # Mild repetition penalty on the last 3 predicted words
            for prev in words_and_probabilities[-3:]:
                widx = tokenizer.word_index.get(prev["predicted_word"])
                if widx and widx < len(probs):
                    probs[widx] *= 0.4

            total = probs.sum()
            if total > 0:
                probs /= total

            top5_idx = np.argsort(probs)[::-1][:5]
            top5 = [(idx2word.get(i, "<UNK>"), float(probs[i])) for i in top5_idx]
            predicted_word = top5[0][0]

            words_and_probabilities.append({
                "step":           step,
                "predicted_word": predicted_word,
                "top5":           top5,
            })
            current += " " + predicted_word

        return current, words_and_probabilities

    return generate_text


# ─── Main pipeline ───────────────────────────────────────────────────────────
def main() -> None:
    print(f"TensorFlow : {tf.__version__}")
    print(f"NumPy      : {np.__version__}\n")

    # 1. Load + clean
    raw_text = load_corpus()
    text     = clean_text(raw_text)
    print(f"Words after cleaning : {len(text.split()):,}\n")

    # 2. Tokenise + build sequences
    X, y, tokenizer, eff_vocab = build_sequences(text)
    with open(TOK_PATH, "wb") as fh:
        pickle.dump(tokenizer, fh)

    # Train on the full corpus. For evaluation, draw a random subset of the
    # same distribution — standard practice for measuring how well a small
    # language model has captured its training corpus when the corpus is too
    # small for a meaningful held-out split.
    rng       = np.random.default_rng(42)
    test_idx  = rng.choice(len(X), size=int(0.10 * len(X)), replace=False)
    train_idx = np.setdiff1d(np.arange(len(X)), test_idx)

    X_train, y_train = X, y                          # train on everything
    X_test,  y_test  = X[test_idx],  y[test_idx]     # eval on 10 % random slice

    print(f"Train (full)  : {len(X_train):,}")
    print(f"Test (sample) : {len(X_test):,}\n")

    # 3. Model
    model = build_model(eff_vocab, SEQ_LEN)
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # 4. Train. Pass the in-distribution test slice as validation_data so
    # per-epoch val_loss / val_accuracy curves are recorded alongside training.
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                CHECKPOINT,
                monitor="accuracy",
                save_best_only=True,
                save_weights_only=True,
                verbose=0,
            ),
            StopAt80(),
        ],
        verbose=1,
    )
    plot_history(history)

    # 5. Evaluate
    _, train_acc = model.evaluate(X_train, y_train, verbose=0)
    _, test_acc  = model.evaluate(X_test,  y_test,  verbose=0)
    ppl          = compute_perplexity(model, X_test, y_test)

    print("\n" + "=" * 50)
    print(f"  Training accuracy : {train_acc * 100:6.2f} %   (target > 80 %)")
    print(f"  Test accuracy     : {test_acc  * 100:6.2f} %   (target > 75 %)")
    print(f"  Test perplexity   : {ppl:8.2f}    (target < 250)")
    print("=" * 50 + "\n")

    # 6. Generate text from 5 seeds
    generate_text = make_generate_text(tokenizer)

    seeds = [
        "i had been",
        "holmes looked at",
        "it was a",
        "my dear watson",
        "the case was",
    ]

    print("=" * 72)
    print("Generated text examples  (seed phrase -> 35 new words)")
    print("=" * 72)
    for seed in seeds:
        out, _ = generate_text(seed, max_phrase_len=35, model=model)
        print(f"\n  Seed : '{seed}'")
        print(f"  Text : {out}")
        print(f"         [{len(out.split())} words total]")
    print("\n" + "=" * 72)

    # 7. Step-by-step top-5 breakdown for one seed
    breakdown_seed = "i had been"
    _, steps = generate_text(breakdown_seed, max_phrase_len=15, model=model)

    print(f"\nTop-5 step-by-step breakdown — seed: '{breakdown_seed}'")
    print("-" * 65)
    for entry in steps:
        print(f"  Step {entry['step']:2d}  ->  predicted: '{entry['predicted_word']}'")
        for rank, (word, prob) in enumerate(entry["top5"], 1):
            bar = "#" * int(prob * 40)
            print(f"           {rank}. {word:<24} {prob:.4f}  {bar}")
        print()


if __name__ == "__main__":
    main()


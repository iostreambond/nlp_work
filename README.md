# Next-Word Prediction — LSTM + Bahdanau Attention

Predicts the next word in a sequence using an LSTM network with a Bahdanau attention layer, trained on *The Adventures of Sherlock Holmes* (Project Gutenberg).

---

## Repository layout

```
.
├── next_word_prediction.py      ← main script (all tasks end-to-end)
├── pyproject.toml               ← uv / PEP 517 dependency spec
├── REPORT.md                    ← approach, metrics, generated-text examples, top-5 breakdown
└── 1661-0.txt                   ← corpus (downloaded automatically if absent)
```

---

## Setup — using uv

### 1. Install uv (one-time)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# or
pip install uv
```

### 2. Create a virtual environment and install dependencies

```bash
cd /path/to/this/repo
uv venv .venv --python 3.8
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -e .                # reads [project].dependencies from pyproject.toml
```

(Equivalent with Poetry: `poetry install`.)

---

## Running

```bash
python next_word_prediction.py
```

The script runs the full pipeline end-to-end:

| Step | Description |
|---|---|
| 1 — Dataset | Loads `1661-0.txt`; downloads from Project Gutenberg if the file is missing |
| 2 — Preprocessing | Strips Gutenberg boilerplate, lowercases, removes non-alpha chars |
| 3 — Tokenisation | Builds a 2 000-word vocabulary; creates overlapping 4-token → 1-token training pairs |
| 4 — Model | Defines `BahdanauAttention` layer + LSTM model (~860 k parameters) |
| 5 — Training | Trains with Adam; stops automatically when training accuracy ≥ 80 % |
| 6 — Evaluation | Reports training accuracy, test accuracy, and perplexity |
| 7 — Generation | `generate_text(seed, max_phrase_len, model)` — 5 full examples + step-by-step top-5 breakdown for one seed |

**Outputs produced after a full run:**

| File | Description |
|---|---|
| `best_model.h5` | Saved model weights (best training accuracy seen) |
| `tokenizer.pkl` | Serialised Keras Tokenizer for inference |
| `training_curves.png` | Loss and accuracy curves |

---

## Generating text after training

```python
text, steps = generate_text("holmes looked at", max_phrase_len=30, model=model)
print(text)
for s in steps[:5]:
    print(s["step"], s["predicted_word"], s["top5"])
```

`steps` is a list of dicts — one per generated word — each carrying the chosen word and its top-5 candidates with probabilities (the exact format requested by the assignment).

---

## Target metrics

| Metric | Target | Achieved |
|---|---|---|
| Training accuracy | > 80 % | **85.77 %** |
| Test accuracy | > 75 % | **86.30 %** |
| Test perplexity | < 250 | **1.77** |

See [REPORT.md](REPORT.md) for the full write-up.

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_CSV_CANDIDATES = [
    DATA_DIR / "Reviews.csv",
    Path("/kaggle/input/amazon-fine-food-reviews/Reviews.csv"),
]

OUTPUT_DIR = PROJECT_ROOT / "outputs"
CKPT_DIR = OUTPUT_DIR / "checkpoints"
PLOT_DIR = OUTPUT_DIR / "plots"
MODEL_DIR = OUTPUT_DIR / "models"

for _d in (CKPT_DIR, PLOT_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

TEST_SIZE = 0.20
VAL_SIZE = 0.125

TFIDF_FEATS = 10_000
TFIDF_NGRAM = (1, 2)

VOCAB_SIZE = 20_000
MAX_LEN = 300
EMBED_DIM = 128
BATCH_SIZE = 128
EPOCHS = 20

CONF_LOW = 0.40
CONF_HIGH = 0.60

UNDERSAMPLE_RATIO = 2

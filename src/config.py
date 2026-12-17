
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "datasets" / "raw" / "data"
RESULTS_DIR = ROOT_DIR / "results"
CACHE_DIR = ROOT_DIR / ".cache"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CORPUS_PATH = DATA_DIR / "corpus.jsonl"
TRAIN_PATH = DATA_DIR / "claims_train.jsonl"
DEV_PATH = DATA_DIR / "claims_dev.jsonl"
TEST_PATH = DATA_DIR / "claims_test.jsonl"

RANDOM_SEED = 42

TOP_K = 5
CANDIDATE_K = 20
RRF_K = 60
BATCH_SIZE = 32

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

NLI_MODEL = (
    "cross-encoder/nli-distilroberta-base"
)

NLI_BATCH_SIZE = 16
NLI_MAX_LENGTH = 512

LABELS = [
    "SUPPORTS",
    "REFUTES",
    "NO_INFORMATION",
]

# Initial experimental settings
# Subject to development-set tuning
EVIDENCE_THRESHOLD = 0.60

ROUTING_ALPHA = 0.5
ROUTING_THRESHOLD = 0.40

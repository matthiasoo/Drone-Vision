from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
CACHE_DIR = OUTPUT_DIR / "cache"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

VIDEO_DIR = DATA_DIR / "video"
AUDIO_DIR = DATA_DIR / "audio"
LOG_DIR = DATA_DIR / "logs"

SESSION_JSON = DATA_DIR / "session.json"
SYNC_JSON = LOG_DIR / "sync.json"
ARRAY_XML = DATA_DIR / "geom.xml"

CAMERAS_JSON = RESULTS_DIR / "cameras.json"

SPEED_OF_SOUND = 343.0

IMAGE_SIZE = (1920, 1080)
VIDEO_FPS = 60.0

TEST_FLIGHTS = (103,)
VAL_FLIGHTS = (102,)
TRAIN_FLIGHTS = (100, 101, 104, 105, 106)

def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
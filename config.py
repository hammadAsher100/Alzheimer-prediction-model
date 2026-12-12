"""Central configuration for the Alzheimer MRI Classification pipeline."""

from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from dataclasses import asdict, dataclass
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "Dataset"
DATA_DIR = DATASET_ROOT / "OriginalDataset"
# Strictly ignored; kept as a constant only to assert exclusion.
AUGMENTED_DIR = DATASET_ROOT / "AugmentedAlzheimerDataset"

DATA_WORK_DIR = PROJECT_ROOT / "data"
SPLITS_CSV = DATA_WORK_DIR / "splits.csv"
CACHE_DIR = DATA_WORK_DIR / "cache"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
AUDIT_DIR = OUTPUT_DIR / "audit"
LOG_DIR = OUTPUT_DIR / "logs"
DEMO_DIR = PROJECT_ROOT / "demo_images"

CLASS_NAMES = [
    "NonDemented",
    "VeryMildDemented",
    "MildDemented",
    "ModerateDemented",
]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

SEED = 42

# Defaults for the CLI, evaluation and Streamlit. Training keeps its own settings.
INFERENCE_TAG = "v2"
INFERENCE_TTA = True

# Hardware & CPU tier settings
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 0  # Required for Windows CPU + cached tensor pipeline
PIN_MEMORY = torch.cuda.is_available()

# Model & input configuration (CPU tier: ConvNeXt V2-Femto + ResNet-18, 128px start)
CONVNEXT_VARIANT = "femto"
CONVNEXT_PRETRAINED_TAG = "convnextv2_femto.fcmae_ft_in1k"
ESTABLISHED_BACKBONE = "resnet18"
IMAGE_SIZE = int(os.environ.get("ALZ_IMAGE_SIZE", "128"))
BATCH_SIZE = 32

# Preprocessing constants (ImageNet stats after grayscale->RGB replication)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Split fractions (StratifiedGroupKFold approximations: ~70 / 15 / 15)
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15
CV_FOLDS = 5

# Leakage audit thresholds (Section 4a, tuned on OriginalDataset contact sheet)
PHASH_TIGHT_HAMMING = -1
PHASH_MAX_HAMMING = 4
PHASH_MIN_COSINE = 0.975
EMBED_MIN_COSINE = 0.98
CONTACT_SHEET_PAIRS = 20

# Training defaults
MODEL1_FINETUNE_EPOCHS = 14
MODEL1_FINETUNE_LR = 1e-4
MODEL1_SCRATCH_EPOCHS = 60
MODEL1_SCRATCH_LR = 1e-3
RESNET18_EPOCHS = 20
RESNET18_LR = 1e-4
HYBRID_STAGE1_EPOCHS = 5
HYBRID_STAGE1_LR = 1e-3
HYBRID_STAGE2_EPOCHS = 10
HYBRID_STAGE2_BRANCH_A_LR = 2e-5
HYBRID_STAGE2_BRANCH_B_LR = 1e-4
HYBRID_STAGE2_HEAD_LR = 5e-4

WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
DROP_PATH_RATE = 0.1
GRAD_CLIP_NORM = 1.0
WARMUP_EPOCHS = 2
EARLY_STOP_PATIENCE = 10
IMBALANCE_STRATEGY = "sampler"  # Locked after Gate 2 val-only ablation (sampler=0.6314 vs class_weight=0.4350 vs plain=0.3234)

# Default checkpoint paths
MODEL1_BEST_CKPT = OUTPUT_DIR / "model1_best.pt"
MODEL1_LAST_CKPT = OUTPUT_DIR / "model1_last.pt"
MODEL1_SCRATCH_BEST_CKPT = OUTPUT_DIR / "model1_scratch_best.pt"
MODEL1_SCRATCH_LAST_CKPT = OUTPUT_DIR / "model1_scratch_last.pt"
RESNET18_BEST_CKPT = OUTPUT_DIR / "resnet18_best.pt"
RESNET18_LAST_CKPT = OUTPUT_DIR / "resnet18_last.pt"
MODEL2_BEST_CKPT = OUTPUT_DIR / "model2_best.pt"
MODEL2_LAST_CKPT = OUTPUT_DIR / "model2_last.pt"


@dataclass
class RuntimeConfig:
    """Serializable snapshot of runtime configuration embedded in checkpoints."""

    seed: int = SEED
    device: str = DEVICE
    num_workers: int = NUM_WORKERS
    convnext_variant: str = CONVNEXT_VARIANT
    convnext_pretrained_tag: str = CONVNEXT_PRETRAINED_TAG
    established_backbone: str = ESTABLISHED_BACKBONE
    image_size: int = IMAGE_SIZE
    batch_size: int = BATCH_SIZE
    class_names: tuple[str, ...] = tuple(CLASS_NAMES)
    imbalance_strategy: str = IMBALANCE_STRATEGY
    label_smoothing: float = LABEL_SMOOTHING
    drop_path_rate: float = DROP_PATH_RATE
    weight_decay: float = WEIGHT_DECAY

    def to_dict(self) -> dict:
        return asdict(self)


def get_runtime_config(**overrides) -> dict:
    """Return a dict snapshot of RuntimeConfig with optional overrides."""
    cfg = RuntimeConfig()
    data = cfg.to_dict()
    data.update(overrides)
    return data

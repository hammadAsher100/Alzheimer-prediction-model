"""Labels and visual constants shared by the prediction and evaluation views."""

from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
METRICS_DIR = ROOT / "outputs" / "metrics"
DEMO_DIR = ROOT / "demo_images"

STAGES = ("NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented")
STAGE_NAMES = dict(zip(STAGES, ("Non demented", "Very mild", "Mild", "Moderate")))
STAGE_SHORT = dict(zip(STAGES, ("Non", "Very mild", "Mild", "Moderate")))
STAGE_COLORS = dict(zip(STAGES, ("#A9B4BB", "#85B8AE", "#DFBC78", "#D5917E")))
DEMO_OPTIONS = {
    f"{prefix}_{number}": f"{STAGE_NAMES[stage]} {number}"
    for stage, prefix in zip(STAGES, ("non", "verymild", "mild", "moderate"))
    for number in (1, 2)
}

MODEL_KEYS = ("model1", "model2")
MODEL_NAMES = {"model1": "Model 1", "model2": "Model 2", "resnet18": "ResNet-18 baseline", "logit_average": "Logit-Average"}
MODEL_ARCHITECTURES = {"model1": "ConvNeXt V2-Femto", "model2": "ConvNeXt V2-Femto + ResNet-18"}
MODEL_COLORS = {"model1": "#D8D4CC", "model2": "#F5A623", "resnet18": "#87B6AA", "logit_average": "#D5917E"}
SPLITS = ("train", "val", "test")
SPLIT_NAMES = {"train": "Train", "val": "Val", "test": "Test"}

INK = "#F2EFE9"
MUTED = "#ABB1B9"
SURFACE = "#11151B"
LINE = "#28313C"
ACCENT = "#F5A623"


def stage_name(stage: str) -> str:
    return STAGE_NAMES.get(stage, stage)

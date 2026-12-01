from pathlib import Path

from ..dataset import load_annotations
from ..metrics import evaluate
from ..prompts import build_prompt

DEFAULT_ANNOTATIONS = Path(__file__).resolve().parents[2] / 'data' / 'PunctumOmni-Bench' / 'test.json'
METRIC_NAMES = ('accuracy', 'mIoU', 'joint@0.3', 'joint@0.5', 'joint@0.7')

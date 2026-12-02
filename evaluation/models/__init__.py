from .download import resolve_model
from .qwen import QwenModel
from .minicpm import MiniCPMModel

FAMILIES = ('qwen25', 'qwen3', 'minicpm')


def load_model(model, family, max_frames=64, max_new_tokens=None):
    if family == 'minicpm':
        return MiniCPMModel(model, max_frames, max_new_tokens)
    return QwenModel(model, family, max_frames, max_new_tokens)

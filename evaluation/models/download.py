from pathlib import Path


HF_REPOSITORY = 'abdurad/PunctumOmni'
MODEL_NAMES = (
    'Punctum2.5-Omni-SFT',
    'Punctum2.5-Omni-RL',
    'Punctum2.5-Omni-SFT-RL',
    'Punctum3-Omni-SFT',
    'Punctum-MiniCPM-SFT',
)
CHECKPOINT_DIR = Path(__file__).resolve().parents[2] / 'checkpoints'


def resolve_model(model):
    path = Path(model).expanduser()
    if path.is_dir():
        return str(path.resolve())

    name = model[len(HF_REPOSITORY) + 1:] if model.startswith(HF_REPOSITORY + '/') else model
    if name in MODEL_NAMES:
        local = CHECKPOINT_DIR / name
        if model == name and (local / 'config.json').is_file():
            return str(local.resolve())
        from huggingface_hub import snapshot_download

        root = snapshot_download(repo_id=HF_REPOSITORY, allow_patterns=[name + '/**'])
        return str(Path(root) / name)
    if model == HF_REPOSITORY:
        raise ValueError('Choose a model name, for example --model Punctum2.5-Omni-SFT')
    return model

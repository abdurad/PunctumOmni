#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root after installing and preparing LLaMA-Factory.
LLAMAFACTORY_DIR="${LLAMAFACTORY_DIR:-external/LLaMA-Factory}"
MODEL="${MODEL:-Qwen/Qwen2.5-Omni-7B}"
DATA="${DATA:-data/PunctumOmni/sharegpt_train_stage1.json}"
MEDIA_DIR="${MEDIA_DIR:-data/PunctumOmni}"
OUTPUT_DIR="${OUTPUT_DIR:-results/training/punctum25_sft}"
RUN_NAME="${RUN_NAME:-Punctum2.5-Omni-SFT}"
REPORT_TO="${REPORT_TO:-none}"
CONFIG="${CONFIG:-training/sft/configs/qwen25_omni.yaml}"

SUPPORT_DIR="${SUPPORT_DIR:-training/sft/support}"

for file in mm_plugin.py template.py; do
    if ! cmp -s "$SUPPORT_DIR/$file" "$LLAMAFACTORY_DIR/src/llamafactory/data/$file"; then
        echo "Copy $SUPPORT_DIR/$file into your LLaMA-Factory checkout as described in training/sft/README.md." >&2
        exit 1
    fi
done

export PYTHONPATH="$LLAMAFACTORY_DIR/src:${PYTHONPATH:-}"
export FORCE_TORCHRUN=1
export NPROC_PER_NODE="${GPUS_PER_NODE:-8}"

runtime_config=$(python - "$CONFIG" "$MODEL" "$DATA" "$MEDIA_DIR" "$OUTPUT_DIR" "$RUN_NAME" "$REPORT_TO" <<'PY'
import json
import os
import sys
from pathlib import Path

import yaml

config_path, model, data, media_dir, output_dir, run_name, report_to = sys.argv[1:]
annotations = Path(data).expanduser().resolve()
media = Path(media_dir).expanduser().resolve()
if not annotations.is_file():
    raise FileNotFoundError(f'Training annotations not found: {annotations}')
if not media.is_dir():
    raise FileNotFoundError(f'Media directory not found: {media}')
output = Path(output_dir).expanduser().resolve()
runtime_dir = output.parent / (output.name + '_config')
runtime_dir.mkdir(parents=True, exist_ok=True)
settings = yaml.safe_load(Path(config_path).read_text())
registry = json.loads(Path('training/sft/dataset_info.json').read_text())
registry['PunctumOmni_sft']['file_name'] = str(annotations)
model_path = Path(model).expanduser()
settings.update(
    model_name_or_path=str(model_path.resolve()) if model_path.is_dir() else model,
    dataset_dir=str(runtime_dir),
    media_dir=str(media),
    deepspeed=str(Path(settings['deepspeed']).resolve()),
    tokenized_path=str(runtime_dir / 'tokenized'),
    output_dir=str(output),
    run_name=run_name,
    report_to=report_to,
)
if os.environ.get('RESUME_FROM_CHECKPOINT'):
    settings['resume_from_checkpoint'] = str(Path(os.environ['RESUME_FROM_CHECKPOINT']).expanduser().resolve())
for name, text in [
    ('dataset_info.json', json.dumps(registry, indent=2) + '\n'),
    ('train.yaml', yaml.safe_dump(settings, sort_keys=False)),
]:
    target = runtime_dir / name
    temporary = runtime_dir / (name + f'.{os.getpid()}.tmp')
    temporary.write_text(text)
    temporary.replace(target)
print(runtime_dir / 'train.yaml')
PY
)

python -m llamafactory.cli train "$runtime_config"

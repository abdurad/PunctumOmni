# Caption-based QA construction

These tools support audiovisual question generation, text-only shortcut screening, and annotation refinement with open-weight models. They can help build question-answering datasets from existing captioning datasets that provide temporal segment boundaries and audio/visual descriptions. The models operate on captions rather than raw media.

The tools are adapted from the PunctumOmni construction process and can be used independently or combined for a new dataset. Human review is recommended before using generated annotations for evaluation.

## Installation

Use a separate environment and install a vLLM build compatible with your GPUs:

```bash
python -m pip install -r data_construction/requirements.txt
```

Run commands from the repository root. Models can be Hugging Face IDs or local checkpoint paths. The original model choices are Qwen3-235B-A22B-Instruct-2507 for generation, DeepSeek-V3 for screening, and DeepSeek-R1 for refinement. Allocate sufficient GPU memory for the selected model; the defaults use tensor parallelism of 8 and pipeline parallelism of 2 (16 GPU processes).

## Input and output

Provide a JSON array or JSONL file with these fields:

- `id`, `duration`, and `category`: video metadata.
- `seg_time`: start/end timestamp pairs for the segments.
- `audio_captions` and `video_captions`: descriptions aligned with those segments.
- `segment_num`: the number of segments.

See [examples/captions.json](examples/captions.json) for a fictional input. Screening and refinement also require a `generated_qa` list containing `Type`, `Modality`, `Question`, `Choice`, `Answer`, and `Timestamp`; `Explanation` supplies the generation rationale when available. See [examples/questions.json](examples/questions.json).

Each tool writes JSONL, preserving the video descriptions and storing questions under `generated_qa`. Its output can be passed directly to another tool. Choose a new output path for each run.

## Generate questions

```bash
python -m data_construction.generation.generate \
  --input data_construction/examples/captions.json \
  --output results/data_construction/generated.jsonl \
  --model Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --tensor-parallel 8 --pipeline-parallel 2
```

The prompt requests five question types, four answer options, modality assignments, explanations, and supporting temporal intervals.

## Screen text-only shortcuts

```bash
python -m data_construction.screening.screen \
  --input results/data_construction/generated.jsonl \
  --output results/data_construction/screened.jsonl \
  --model deepseek-ai/DeepSeek-V3 \
  --tensor-parallel 8 --pipeline-parallel 2
```

Only the question and choices are shown to the model. The output adds `screening.answer` and `screening.is_leaky`. A matching answer flags possible text-only answerability; it does not prove a shortcut. Add `--drop-flagged` to remove matching answers and unparseable judgments.

## Refine annotations

Select one of these modules:

| Module under `data_construction.refinement` | Purpose |
|---|---|
| `assess_quality` | Score caption support and modality/type consistency from 1 to 3 |
| `repair_annotations` | Repair annotation wording, options, answers, and modality/type labels |
| `audit_timestamps` | Revise evidence boundaries using the caption segments |
| `improve_distractors` | Refine question wording and construct plausible distractors |

For example:

```bash
python -m data_construction.refinement.audit_timestamps \
  --input results/data_construction/screened.jsonl \
  --output results/data_construction/audited.jsonl \
  --model deepseek-ai/DeepSeek-R1 \
  --tensor-parallel 8 --pipeline-parallel 2
```

Replace `audit_timestamps` with another module to run that operation. Quality assessment records a `quality` report; repair records a `repair` report and applies accepted revisions. Timestamp auditing updates `Timestamp`, and distractor refinement updates `Question`, `Choice`, and `Answer`. Failed response parsing is recorded under `processing_errors` for inspection.

For quality assessment, `--drop-flagged` retains only score 3. For repair, it retains only accepted repairs (score 1).

## Launch scripts

Editable launch scripts are available under [scripts/data_construction](../scripts/data_construction/):

```bash
INPUT=data_construction/examples/captions.json \
OUTPUT=results/data_construction/generated.jsonl \
bash scripts/data_construction/generate.sh

STAGE=audit_timestamps \
INPUT=results/data_construction/generated.jsonl \
OUTPUT=results/data_construction/audited.jsonl \
bash scripts/data_construction/refine.sh
```

Set `MODEL`, `TENSOR_PARALLEL`, and `PIPELINE_PARALLEL` as needed. The Python commands also accept `--batch-size`, `--limit`, `--max-model-len`, `--max-tokens`, `--temperature`, and `--top-p`. Defaults follow the original scripts: temperature 0.6, top-p 0.9, and up to 4,096 generated tokens. Model outputs depend on the selected checkpoint, captions, and generation settings.

DeepSeek-R1's response budget includes both reasoning and the final JSON. For reasoning-heavy refinement, particularly `improve_distractors`, use `--max-tokens 8192` or set `MAX_TOKENS=8192` in the launcher. Our distractor-refinement smoke test completed with 8,192 available tokens after its response was truncated at 4,096. The default remains 4,096.

```bash
STAGE=improve_distractors \
MAX_TOKENS=8192 \
INPUT=results/data_construction/audited.jsonl \
OUTPUT=results/data_construction/refined.jsonl \
bash scripts/data_construction/refine.sh
```

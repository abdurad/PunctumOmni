# ChronusOmni

Grounding and answer accuracy are evaluated in separate runs. Grounding uses the question as the event query; no answer or options are included. The wrapper retains the native 64-frame preprocessing, timestamp encoding, and Whisper/BEATs audio encoders.

## Setup

From the PunctumOmni repository root:

```bash
git clone https://github.com/YJCX330/Chronus.git external/Chronus
git -C external/Chronus checkout f9730d2294e90f6090ec960ac4810d896278234d
```

Prepare a separate environment following the [official instructions](https://github.com/YJCX330/Chronus). Ensure `ffmpeg` and `ffprobe` are on your PATH. The wrapper uses SDPA and relocates the audio-encoder paths at load time. Include `large-v3.pt` and `BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt` in the checkpoint directory, following the official encoder setup.

Download the weights and processor files from [mxxxxxxxxxxxxxxxxx/ChronusOmni](https://huggingface.co/mxxxxxxxxxxxxxxxxx/ChronusOmni) into `checkpoints/ChronusOmni/`, or pass another local checkpoint with `--model`.

## Run

Download the benchmark videos following the [PunctumOmni-Bench guide](../benchmarks/punctumomni.md). From the repository root:

```bash
bash scripts/evaluation/run_chronus.sh
```

The launch script runs:

```bash
python -m evaluation.models.chronus \
  --model checkpoints/ChronusOmni \
  --task grounding \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/chronus/grounding \
  --gpus 1
```

Use `--task mcq` and a separate output directory for answer accuracy.

Use `--gpus 8` for eight independent GPU workers. Add `--limit 8` for a quick check, or `--resume` to continue the same run. Each model copy uses one GPU with sufficient memory.

## Results

The output directory contains `metrics.json`, `parsed_predictions.jsonl`, worker logs, and raw responses under `predictions/`. Add `--score-only` to the Python command to recompute scores without loading the model.

This release wrapper has not yet been validated in a new GPU run.

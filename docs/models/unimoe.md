# Uni-MoE-2.0-Omni

Our wrapper calls the official Uni-MoE model classes and handles benchmark inputs, prediction saving, resuming, and scoring.

## Official code and environment

From the PunctumOmni repository root, download the source into `external/Uni-MoE/`:

```bash
git clone https://github.com/HITsz-TMG/Uni-MoE.git external/Uni-MoE
git -C external/Uni-MoE checkout 6f18a7aedfdc3ade10cd1a992e28b29d1650db38
```

Use a separate Python 3.11 environment with PyTorch 2.7.1 and matching TorchVision installed for your GPU platform. Our successful evaluation used ROCm 6.2.4 and DeepSpeed 0.17.1. Install the following dependencies:

```bash
python -m pip install \
  transformers==4.51.3 \
  tokenizers==0.21.4 \
  huggingface-hub==0.33.0 \
  accelerate==1.7.0 \
  numpy==1.26.4 \
  av==15.0.0 \
  decord==0.6.0 \
  librosa==0.11.0 \
  soundfile==0.13.1 \
  pillow==11.2.1 \
  einops==0.8.1 \
  timm==1.0.15 \
  safetensors==0.5.3 \
  sentencepiece==0.2.0
```

These versions were validated with the existing GPU environment; installation from an empty environment has not been tested. The [official environment instructions](https://github.com/HITsz-TMG/Uni-MoE/tree/master/Uni-MoE-2#2-set-up-environment) reference a requirements file absent from the source revision above. Ensure `ffmpeg` and `ffprobe` are on your PATH.

## Compatibility edits

Apply these edits to the downloaded source before evaluation.

In both `Uni-MoE-2/uni_moe/model/modeling_out.py` and `Uni-MoE-2/uni_moe/model/modeling_qwen_grin_moe.py`, replace:

```python
from uni_moe.model.image_generator.image_generator import image_generator
```

with:

```python
def image_generator(*args, **kwargs):
    from uni_moe.model.image_generator.image_generator import image_generator as build
    return build(*args, **kwargs)
```

This defers unused image-generation dependencies. For multi-GPU inference, in `Uni-MoE-2/uni_moe/model/modeling_qwen_grin_moe.py`, replace:

```python
all_aux_loss = torch.mean(torch.cat([l.unsqueeze(0) for l in all_aux_loss], dim=0))
```

with:

```python
all_aux_loss = torch.mean(torch.cat([l.to(logits.device).unsqueeze(0) for l in all_aux_loss], dim=0))
```

This places the auxiliary scalars on the same GPU before combining them.

## Weights

Download the weights and processor files from [HIT-TMG/Uni-MoE-2.0-Omni](https://huggingface.co/HIT-TMG/Uni-MoE-2.0-Omni) into:

```text
checkpoints/
└── Uni-MoE-2.0-Omni/
    ├── config.json
    ├── model-*.safetensors
    ├── model.safetensors.index.json
    └── tokenizer and processor files
```

The checkpoint version used for our experiments is `e4bdc0346ccd025b4994f3b61fe19567f5fe80cb`. Set `--model /path/to/checkpoint` if you store it elsewhere.

## Run

Download the videos following the [PunctumOmni-Bench guide](../benchmarks/punctumomni.md). From the repository root:

```bash
bash scripts/evaluation/run_unimoe.sh
```

The script runs the following command; edit the paths or GPU settings as needed:

```bash
python -m evaluation.models.unimoe \
  --model checkpoints/Uni-MoE-2.0-Omni \
  --video-dir data/PunctumOmni-Bench/videos \
  --output-dir results/punctumomni/unimoe \
  --gpus 2 \
  --gpus-per-model 2
```

Use `--gpus 8 --gpus-per-model 2` for four model copies across eight GPUs. Add `--limit 8` and use a separate results directory for a quick check. A single GPU can use `--gpus 1 --gpus-per-model 1` if it has enough memory for the weights and audiovisual inputs.

The wrapper uses the benchmark prompts, up to 64 video frames, full mono 16 kHz audio, and greedy generation with a 512-token response limit.

## Results

The output directory contains `metrics.json`, `parsed_predictions.jsonl`, and raw responses under `predictions/`. Scoring runs automatically. Add `--resume` to the Python command to continue an interrupted run and retry failed questions.

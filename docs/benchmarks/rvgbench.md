# RVG-Bench

The 1,890 annotations used in our experiments are included in `data/rvgbench/annotations.jsonl`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the videos from the [official source](https://huggingface.co/datasets/fyrisk159/RVG-Bench/tree/d2f9126109a8945283a0f722ef5a540f81636287/videos). Pass `/path/to/RVG-Bench/videos` as `--video-dir`; it must contain `Fun-QA/C_KT_10_0241_0324.mp4` and the other videos named in the annotations. Preserve the released filenames and subdirectories. Media are not included in this repository.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark rvgbench \
  --model abdurad/PunctumOmni \
  --subfolder Punctum2.5-Omni-SFT \
  --family qwen25 \
  --prompt-style detailed \
  --video-dir /path/to/RVG-Bench/videos \
  --output-dir results/rvgbench/punctum25_sft \
  --gpus 1
```

Annotations are selected automatically. For the base model, use `--model Qwen/Qwen2.5-Omni-7B` and omit `--subfolder`. Local checkpoints and the other model families use the same options. Only the detailed benchmark prompt is supported. Increase `--gpus` for multiple workers; use a separate results directory for every model.

## Scores

This is **evidence-only evaluation**: the model receives the question and audiovisual input and predicts one interval. No choices or reference answer are included in the prompt.

`metrics.json` reports mIoU and IoU@0.3/0.5/0.7, with breakdowns by question category, required modality, and source. These use the standard single-interval IoU formula from our earlier local evaluator. All queries remain in the denominator; failed or invalid predictions receive zero. Reference timestamps are not rounded or clipped. This is the local scoring implementation used in our experiments, not an imported official evaluator.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark rvgbench \
  --predictions results/rvgbench/punctum25_sft/shards \
  --output-dir results/rvgbench/punctum25_sft_rescored
```

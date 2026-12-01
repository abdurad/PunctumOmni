# EVA-Omni

The 1,027 annotations used in our experiments are included in `data/evaomni/test_file.json`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the videos from the [official source](https://huggingface.co/datasets/VisionXLab/EvaOmni-Dataset/tree/5a1cc2051e7a7e9264f03bc9e31a2fd23dc38654/resized_video). Pass `/path/to/EvaOmni/resized_video` as `--video-dir`. Preserve the released filenames and subdirectories. Media are not included in this repository.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark evaomni \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir /path/to/EvaOmni/resized_video \
  --output-dir results/evaomni/punctum25_sft \
  --gpus 1
```

Use `--gpus 8` for eight GPU workers, or add `--limit 8` for a quick check.

## Scores

Results are saved in `metrics.json`, including the actual evaluated count for each run.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark evaomni \
  --predictions results/evaomni/punctum25_sft/predictions \
  --output-dir results/evaomni/punctum25_sft/scores
```

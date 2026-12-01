# CG-Bench Mini

The 3,000 annotations used in our experiments are included in `data/cgbench/cgbench_mini.json`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the videos from the [official source](https://github.com/CG-Bench/CG-Bench). Pass `/path/to/CG-Bench/videos` as `--video-dir`; it must contain `3ZpmN3-2-Zo.mp4` and the other videos named in the annotations. Preserve the released filenames and subdirectories. Media are not included in this repository.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark cgbench \
  --model abdurad/PunctumOmni \
  --subfolder Punctum2.5-Omni-SFT \
  --family qwen25 \
  --prompt-style detailed \
  --video-dir /path/to/CG-Bench/videos \
  --output-dir results/cgbench/punctum25_sft \
  --gpus 1
```

Annotations are selected automatically. For the base model, use `--model Qwen/Qwen2.5-Omni-7B` and omit `--subfolder`. Local checkpoints and the other model families use the same options. Only the detailed benchmark prompt is supported. Increase `--gpus` for multiple workers; use a separate results directory for every model.

## Scores

The model predicts one interval. Grounding uses the official interval-set IoU: overlapping reference intervals are merged, and the predicted interval is compared with their union. It does not select the best individual reference interval.

To match the reported experiments, mIoU is averaged over successful inference outputs, including malformed responses as zero IoU; inference failures are excluded from that grounding average and counted separately. Answer accuracy uses all questions. The earlier saved Qwen2.5 SFT grounding aggregate used 2,998 successful outputs out of 3,000 questions. `metrics.json` includes the actual evaluated count for each run.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark cgbench \
  --predictions results/cgbench/punctum25_sft/shards \
  --output-dir results/cgbench/punctum25_sft_rescored
```

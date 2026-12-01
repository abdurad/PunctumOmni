# EVA-Omni

The 1,027 annotations used in our experiments are included in `data/evaomni/test_file.json`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the videos from the [official source](https://huggingface.co/datasets/VisionXLab/EvaOmni-Dataset/tree/5a1cc2051e7a7e9264f03bc9e31a2fd23dc38654/resized_video). Pass `/path/to/EvaOmni/resized_video` as `--video-dir`; it must contain `179.mp4` and the other videos named in the annotations. Preserve the released filenames and subdirectories. Media are not included in this repository.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark evaomni \
  --model abdurad/PunctumOmni \
  --subfolder Punctum2.5-Omni-SFT \
  --family qwen25 \
  --prompt-style detailed \
  --video-dir /path/to/EvaOmni/resized_video \
  --output-dir results/evaomni/punctum25_sft \
  --gpus 1
```

Annotations are selected automatically. For the base model, use `--model Qwen/Qwen2.5-Omni-7B` and omit `--subfolder`. Local checkpoints and the other model families use the same options. Only the detailed benchmark prompt is supported. Increase `--gpus` for multiple workers; use a separate results directory for every model.

## Scores

This reproduces our **single-interval adaptation**: the same predicted interval is used for audio and visual evidence. The benchmark annotations retain their separate audio and visual reference evidence. Use the released resized videos, not newly cropped source videos. Our native model adapters retain up to 64 frames and their existing audio preprocessing, rather than the publication's 1 FPS setup.

`metrics.json` reports answer accuracy, C.G., B.G., answer-weighted Mean, threshold scores, and breakdowns by level and capability (including Multi-hop Reasoning).

- **Mean:** answer correctness × average audio/visual set IoU.
- **C.G.:** answer correctness × average audio/visual evidence hit rate. Any positive-duration overlap counts as a hit.
- **B.G.:** answer correctness × the smaller audio/visual set IoU.

All questions remain in the denominator. Failed or invalid predictions receive zero, including responses without one unambiguous answer and one valid interval. These are our adapted model evaluations, not a claim to reproduce separately predicted audio/visual evidence or published baseline scores.

To score saved responses:

```bash
python -m evaluation.score \
  --benchmark evaomni \
  --predictions results/evaomni/punctum25_sft/shards \
  --output-dir results/evaomni/punctum25_sft_rescored
```

# EVA-Omni

The 1,027 annotations used in our experiments are included in `data/evaomni/test_file.json`. Install the requirements for your model family from the [evaluation README](../../evaluation/README.md).

## Videos

Download the [released resized videos](https://huggingface.co/datasets/VisionXLab/EvaOmni-Dataset/tree/5a1cc2051e7a7e9264f03bc9e31a2fd23dc38654/resized_video). Keep their three-digit video filenames. Place them beside the annotations in a `videos/` directory:

```text
data/evaomni/
├── test_file.json
└── videos/
    └── <three-digit video_id>.mp4
```

Use `--video-dir data/evaomni/videos`. Videos are downloaded separately and are not included in this repository.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark evaomni \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir data/evaomni/videos \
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

## Attribution and license

Annotations are from [VisionXLab/EvaOmni-Dataset](https://huggingface.co/datasets/VisionXLab/EvaOmni-Dataset), revision `5a1cc2051e7a7e9264f03bc9e31a2fd23dc38654`. The [EVA-Omni repository](https://github.com/VisionXLab/EvaOmni) code is [MIT-licensed](../licenses/evaomni/UPSTREAM_CODE_LICENSE), but the upstream dataset card does not specify an annotation license. This copy does not assign a new license or imply that the code license covers annotations.

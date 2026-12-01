# NExT-GQA

The 5,553 test annotations are included in `data/nextgqa/test.parquet`. Install the requirements for your model family as described in the [evaluation README](../../evaluation/README.md).

## Videos

Download the raw videos using the [official NExT-GQA instructions](https://github.com/doc-doc/NExT-GQA#preparation). Keep their batch directories:

```text
/path/to/videos/
├── 1101/
│   └── 2574374895.mp4
└── ...
```

Pass `/path/to/videos` as `--video-dir`. Do not extract only the annotated segments; evaluate using the full videos.

## Run

From the repository root:

```bash
python -m evaluation.run \
  --benchmark nextgqa \
  --model abdurad/PunctumOmni \
  --subfolder Punctum2.5-Omni-SFT \
  --family qwen25 \
  --prompt-style detailed \
  --video-dir /path/to/videos \
  --output-dir results/nextgqa/punctum25_sft \
  --gpus 1
```

The annotations are selected automatically. For the base model, replace the model arguments with `--model Qwen/Qwen2.5-Omni-7B` and omit `--subfolder`. Local checkpoints and the other model families use the same options as PunctumOmni-Bench. Use `--gpus 8` for eight GPU workers, or add `--limit 8` for a quick check. Use a separate output directory for each run.

## Scores

`metrics.json` contains answer accuracy, **mIoU**, and temporal recall at IoU thresholds 0.3, 0.5, and 0.7. Each prediction is compared with all annotated evidence intervals, and the highest IoU is used. Temporal recall does not require a correct answer; it is different from PunctumOmni-Bench's Joint scores.

To reproduce our earlier evaluations, accuracy is averaged over parsed answers, while mIoU and recall are averaged over parsed evidence predictions with valid references. The evaluated and unparsed counts are included in the metrics. The dedicated parser accepts five options (A–E) and decimal timestamp seconds. Only the detailed prompt used in our reported experiments is supported, for both base and fine-tuned models.

To score saved predictions without rerunning inference:

```bash
python -m evaluation.score \
  --benchmark nextgqa \
  --predictions results/nextgqa/punctum25_sft/shards \
  --output-dir results/nextgqa/punctum25_sft_rescored
```

## Reference

```bibtex
@inproceedings{xiao2024can,
  title={Can I Trust Your Answer? Visually Grounded Video Question Answering},
  author={Xiao, Junbin and Yao, Angela and Li, Yicong and Chua, Tat-Seng},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={13204--13214},
  year={2024}
}
```

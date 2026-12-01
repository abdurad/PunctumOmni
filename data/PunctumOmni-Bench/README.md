# PunctumOmni-Bench

`test.json` contains 784 human-reviewed questions with balanced correct-option positions and unique question IDs. See the [evaluation guide](../../evaluation/README.md) for model and video setup.

## Optional prompt comparison

Reported evaluations use the detailed prompt for both base and fine-tuned models. In our Qwen2.5-Omni comparison, detailed instructions gave the base model stronger grounding performance. This prompt is selected automatically.

To test the original short prompt on PunctumOmni-Bench, add `--prompt-style simple` and use a separate results directory:

```bash
python -m evaluation.run \
  --benchmark punctumomni \
  --model Punctum2.5-Omni-SFT \
  --family qwen25 \
  --video-dir /path/to/videos \
  --output-dir results/punctum25_sft_simple \
  --gpus 1 \
  --prompt-style simple
```

You can also select a base model with its Hugging Face ID. The short-prompt option is available only for PunctumOmni-Bench.

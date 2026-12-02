<h2 align="center">
  <img src="assets/branding/punctumomni-wordmark.png" width="560" alt="PunctumOmni"><br>
  An Evidence-Centric Audiovisual Question Answering Dataset<br> for Temporally Grounded Omni-MLLMs
</h2>

<p align="center">
  <!-- Replace each # with the author's webpage or Google Scholar URL. -->
  <a href="https://scholar.google.com/citations?user=IHrBjIEAAAAJ&hl=en">Abduljalil Radman</a> ·
  <a href="">Iram Fatima Aulakh</a> ·
  <a href="https://github.com/inesriahi">Ines Riahi</a> ·
  <a href="https://scholar.google.com/citations?user=XnrVKRoAAAAJ&hl=en">Zixin Guo</a> ·
  <a href="https://scholar.google.com/citations?user=qQP6WXIAAAAJ&hl=en">Jorma Laaksonen</a>
</p>

<p align="center">
  <a href="https://abdurad.github.io/PunctumOmni/"><img src="assets/badges/project-page.svg" alt="Project Page"></a>
  <img src="assets/badges/arxiv.svg" alt="arXiv">
  <img src="assets/badges/paper.svg" alt="Paper">
  <a href="https://huggingface.co/datasets/abdurad/PunctumOmni"><img src="assets/badges/dataset.svg" alt="Dataset"></a>
  <a href="https://huggingface.co/abdurad/PunctumOmni"><img src="assets/badges/models.svg" alt="Models"></a>
  <img src="assets/badges/leaderboard.svg" alt="Leaderboard">
</p>

This is the official repository for the paper **"PunctumOmni: An Evidence-Centric Audiovisual Question Answering Dataset for Temporally Grounded Omni-MLLMs"**.

## Release status

| Component | Status |
|---|---|
| PunctumOmni-Bench annotations | Uploaded to [Hugging Face](https://huggingface.co/datasets/abdurad/PunctumOmni); included in [`data/PunctumOmni-Bench/`](data/PunctumOmni-Bench/) |
| PunctumOmni-Bench evaluation | GPU-tested with Punctum2.5-Omni-SFT, Punctum3-Omni-SFT, and Punctum-MiniCPM-SFT |
| External grounding evaluation | NExT-GQA, CG-Bench Mini, EVA-Omni, and RVG-Bench implemented; CPU checks complete. RVG-Bench GPU-tested with Punctum2.5-Omni-SFT; remaining GPU checks pending |
| Model weights | Qwen2.5-based SFT, RL, and SFT+RL uploads confirmed; remaining model uploads to be confirmed |
| Training annotations | Coming soon on Hugging Face |
| SFT and RL training code | Coming soon |
| Data-construction pipeline | Coming soon |
| External QA benchmarks | Ten adapters implemented; Daily-Omni, WorldSense, and OmniVideo-Test GPU-tested |
| External baseline models | [Wrappers and guides](evaluation/README.md#external-baseline-models) prepared for Uni-MoE, ChronusOmni, OmniAgent, OmniVideo, Time-R1, VideoChat-R1, TimeLens, and Gemini. Uni-MoE GPU-tested; remaining GPU/API checks pending. |
| Benchmark videos | Coming soon; source videos available through [ChronusAV](https://huggingface.co/datasets/mxxxxxxxxxxxxxxxxx/ChronusAV) |
| Project page, arXiv paper, and leaderboard | Project-page draft prepared; publication, paper links, and leaderboard coming soon |
| Dataset logo | Included in the repository header |

See the [release checklist](docs/release_status.md) for remaining steps.

## Acknowledgements

We thank the authors of [OmniVideo-100K](https://github.com/MiG-NJU/OmniVideo-100K) for providing their training and evaluation code, the authors of [VideoAuto-R1](https://github.com/IVUL-KAUST/VideoAuto-R1) for their RL training framework, and the authors of [ChronusAV](https://huggingface.co/datasets/mxxxxxxxxxxxxxxxxx/ChronusAV) for making their audiovisual data available. We also thank the developers of [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), [Qwen2.5-Omni](https://huggingface.co/Qwen/Qwen2.5-Omni-7B), [Qwen3-Omni](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct), and [MiniCPM-o-4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) for their models and tools, and the authors of the [external benchmarks](evaluation/README.md#benchmarks) for their evaluation resources.

## License

The code is licensed under the [PunctumOmni Research License](LICENSE) for noncommercial academic research and education. Commercial or production use requires separate written permission. Upstream components and datasets retain their respective licenses; see the [benchmark guides](docs/benchmarks/) and [third-party license notices](docs/licenses/README.md).

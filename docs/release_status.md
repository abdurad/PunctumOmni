# Release preparation status

Updated: 2026-12-02. The main [README](../README.md#release-status) shows the current summary. This checklist distinguishes prepared code, completed checks, and uploads; an upload does not establish public availability.

## Completed

- [x] Create the GitHub repository, header, author links, resource badges, and code license.
- [x] Prepare PunctumOmni-Bench annotations: 784 questions with sequential question IDs.
- [x] Upload benchmark annotations and a dataset card to the Hugging Face dataset repository.
- [x] Prepare portable model loading, inference, parsing, and scoring for PunctumOmni-Bench.
- [x] Complete detailed-prompt GPU evaluation for all three SFT model families. Qwen3 matches the reference scores exactly; Qwen2.5 and MiniCPM closely reproduce them.
- [x] Prepare NExT-GQA, CG-Bench Mini, EVA-Omni, and RVG-Bench adapters, annotations, and instructions; complete CPU consistency checks.
- [x] Prepare complete exports of the five PunctumOmni models and their loading checks.
- [x] Confirm uploads for Punctum2.5-Omni-SFT, Punctum2.5-Omni-RL, and Punctum2.5-Omni-SFT-RL.

- [x] Prepare the ten external QA benchmark adapters, experiment annotation files, and video setup guides; all ten reproduce saved SFT accuracy scores on CPU. Daily-Omni, WorldSense, and OmniVideo-Test also checked on GPUs.

- [x] Audit benchmark source licenses and retain additional OmniVideo-100K, EVA-Omni, Daily-Omni, and VALOR license files with scope notes.

- [x] Check the release Qwen2.5 SFT model on PunctumOmni-Bench and RVG-Bench with the portable code: all predictions successful; scores closely reproduce the paper.
- [x] Check Daily-Omni, WorldSense, and OmniVideo-Test on GPUs with the release Qwen2.5 SFT model: full successful coverage and exact saved accuracy scores.
- [x] Prepare a standalone Uni-MoE wrapper around the official implementation, including manual source/checkpoint setup guidance, saving/resuming, scoring, and a launch script. CPU preprocessing checked against the original adapter. Full GPU evaluation completed with 784 successful predictions and no failures; accuracy, mIoU, and Joint@0.5 reproduce the reported scores at two decimal places. Tested dependency versions documented in the model guide.

- [x] Prepare the dataset logo and include it in the main README.
- [x] Prepare a local project-page draft.

- [x] Prepare ChronusOmni, OmniAgent, OmniVideo, Time-R1, VideoChat-R1, and TimeLens wrappers, launch scripts, and model guides. Replay nine task/model combinations against saved outputs on CPU.
- [x] Prepare a separate Gemini API wrapper and guide with terminal-supplied credentials; verify request assembly without API calls.

## Remaining

- [ ] GPU validation of external benchmark evaluation code.
- [ ] Complete external QA GPU checks and validate the new baseline wrappers on GPUs; validate Gemini with an API run.
- [ ] Prepare SFT/RL training scripts, configurations, and instructions.
- [ ] Prepare data-construction code and prompts.
- [ ] Release training annotations on Hugging Face.
- [ ] Release benchmark videos; retain links to the official source in the meantime.
- [ ] Confirm remaining model uploads and finalize the model cards.
- [ ] Finalize annotation redistribution terms. Retain the supplied NExT-GQA and RVG-Bench notices; EVA-Omni, LVOmniBench, and AVUT source cards do not specify annotation licenses; VALOR retains its source CC BY-NC license and research-use statement. OmniVideoBench has conflicting dataset-card and repository declarations.
- [ ] Publish the project page, arXiv/paper links, and leaderboard.
- [ ] Finalize the main README.
- [ ] Confirm intended public access to the code, dataset, and selected models.

Resource URLs are tracked in [release_resources.json](release_resources.json). Update this checklist and the main README together as items are completed.

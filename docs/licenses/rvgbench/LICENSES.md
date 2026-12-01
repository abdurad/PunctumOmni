# Data sources and license scope

## RVG-Bench annotations

Copyright (c) 2026 RVG-Bench authors.

RVG-Bench's original question, reference-answer, temporal-interval, category,
and modality annotation contributions are licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The grant covers rights held by the authors in those contributions and applicable
database rights. It does not extend to rights held by third parties.

When sharing or adapting licensed annotations, credit RVG-Bench and its authors,
link to the license, identify changes, and comply with the noncommercial and
share-alike conditions. The
[legal text](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en)
sets out the full terms.

## Third-party media

The MP4 videos, their audio tracks, and other third-party materials retain their
original licenses and applicable source terms. They are not relicensed under the
RVG-Bench annotation license. The annotation license does not grant additional
rights to use or redistribute those materials. Retain the required original
attribution, source information, and license notices.

| Upstream source | Official source | Published terms |
| --- | --- | --- |
| FunQA | [Dataset card](https://huggingface.co/datasets/fesvhtr/FunQA/blob/main/README.md) · [Project](https://github.com/Nicous20/FunQA#license) | CC BY-NC-SA 4.0 |
| Daily-Omni | [Dataset card](https://huggingface.co/datasets/liarliar/Daily-Omni/blob/main/README.md) | CC BY-NC-SA 4.0 |
| Video-Holmes | [Project notice](https://github.com/TencentARC/Video-Holmes#closed_book-license) · [License file](https://github.com/TencentARC/Video-Holmes/blob/main/License.txt) | Apache-2.0, with a separate academic-use statement and original video owners' copyright notice. |
| WorldSense | [Project](https://github.com/JaaackHongggg/WorldSense) · [Dataset card](https://huggingface.co/datasets/honglyhly/WorldSense/blob/main/README.md) | CC BY 4.0 on GitHub/Hugging Face; the paper states differing terms, detailed below. |

### Video-Holmes

The project publishes an Apache-2.0 license alongside an academic-use statement.
Its video notice identifies the original video owners as the copyright holders.
These are distinct statements; the Apache-2.0 label alone does not establish
redistribution rights for every source video.

### WorldSense

The official repository and Hugging Face card state CC BY 4.0. The paper states
CC BY-NC-SA 4.0 in [Appendix G](https://arxiv.org/html/2502.04326v3#A7) and
CC BY-NC 4.0 in [Appendix H.6](https://arxiv.org/html/2502.04326v3#A8.SS6).
These published statements differ. RVG-Bench records those statements without
replacing the terms applicable to the source version and individual materials.

### Further upstream media

Some source datasets draw videos from other collections. Where a selected video
originates from FineVideo, its original media license and the
[FineVideo Terms of Use](https://huggingface.co/datasets/HuggingFaceFV/finevideo)
also apply, including the applicable sharing, downstream-agreement, and removal
requirements. This does not mean that every Daily-Omni or WorldSense video
originates from FineVideo.

## License metadata

The Hugging Face `cc-by-nc-sa-4.0` license tag describes the RVG-Bench annotation
license only. The dataset is publicly available; public visibility does not change these
license scopes.

## Evaluation prompt templates

The templates and rendering helper in `prompts/` are licensed under Apache-2.0.
See [prompts/LICENSE](prompts/LICENSE) and [prompts/NOTICE](prompts/NOTICE).
This license does not apply to dataset annotations or third-party media.

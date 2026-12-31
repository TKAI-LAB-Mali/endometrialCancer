# Third-party notices

The root [LICENSE](LICENSE) provides the MIT license for the original
contributions and modifications made by the Trustworthy Knowledge-Driven
Artificial Intelligence (TKAI) Lab. Incorporated third-party code retains its
own copyright notices and license terms. The project license does not transfer
ownership of that code to TKAI Lab or replace the notices below.

## RetoMaton and kNN-transformers

This codebase was modified and extended from the original RetoMaton
implementation in [neulab/knn-transformers](https://github.com/neulab/knn-transformers),
maintained by Uri Alon and developed with the upstream contributors. We
acknowledge their implementation of automaton-augmented retrieval and
k-nearest-neighbor language modeling.

The adapted retrieval code includes `knnlm.py`, `retomaton.py`,
`retomaton_gpu.py`, and `retomaton_stats.py`. The runner scripts also build on
upstream code and the Hugging Face examples identified below. TKAI Lab's Local
RetoMaton and EndoRetoMaton adaptations build on this implementation.

- Upstream repository: <https://github.com/neulab/knn-transformers>
- Upstream license reviewed:
  [LICENSE at commit 5b370d2e970713be3fcea31ee2045e75896ef936](https://github.com/neulab/knn-transformers/blob/5b370d2e970713be3fcea31ee2045e75896ef936/LICENSE)
- Copyright notice: **Copyright (c) 2022 NeuLab**
- License: MIT; the complete, unmodified upstream notice is included in
  [licenses/NeuLab-MIT.txt](licenses/NeuLab-MIT.txt).
- Related paper: Uri Alon, Frank Xu, Junxian He, Sudipta Sengupta, Dan Roth, and
  Graham Neubig. [Neuro-Symbolic Language Modeling with Automaton-augmented
  Retrieval](https://proceedings.mlr.press/v162/alon22a.html). ICML, 2022.

Retain the upstream copyright and permission notice when redistributing copies
or substantial portions of the corresponding software. Academic acknowledgment
and citation supplement this notice; they do not replace it.

## Hugging Face Transformers examples

The following files contain code derived from Hugging Face Transformers
examples and retain their Apache License 2.0 headers:

| Files | Retained copyright notice |
| --- | --- |
| `run_clm.py`, `run_dstore.py`, `run_augment.py`, `run_pipe.py`, `run_reto.py`, `run_stats.py`, `run_reto_debug.py` | Copyright 2020 The HuggingFace Inc. team. All rights reserved. |
| `run_translation.py` | Copyright The HuggingFace Team and The HuggingFace Inc. team. All rights reserved. |

The EndoRetoMaton runners adapt the upstream language-modeling examples for
datastore construction, report processing, staging, augmentation, and analysis.
Their header comments identify the modifications made by TKAI Lab.
`run_translation.py` retains the upstream translation example.

- Original language-modeling example:
  <https://github.com/huggingface/transformers/blob/main/examples/pytorch/language-modeling/run_clm.py>
- Original translation examples:
  <https://github.com/huggingface/transformers/tree/main/examples/pytorch/translation>
- License: [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
  A complete copy is included in [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt).

The Apache-licensed material remains subject to that license, including its
notice and redistribution conditions. Keep the copyright and license headers
in the source files when copying or redistributing them.

## External dependencies, model weights, and data

Separately installed packages, downloaded model weights, datasets, pathology
reports, and clinical guideline material are governed by their respective
licenses and access terms. The root software license does not grant additional
rights to these materials.

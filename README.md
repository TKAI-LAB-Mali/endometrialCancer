# EndoRetoMaton

**Guideline-Grounded Neuro-Symbolic Inference for Explainable Endometrial Cancer Staging**

[Paper](https://arxiv.org/abs/2612.45919) · [Local RetoMaton](https://proceedings.mlr.press/v284/mamidala25a.html) · [TKAI Lab](https://tkai-lab-mali.github.io/) · [Reproduction guide](docs/REPRODUCTION.md) · [Analysis and plots](docs/ANALYSIS.md) · [Citations](#citation)

Official research implementation of **EndoRetoMaton (ERM)**, developed by the **Trustworthy Knowledge-Driven Artificial Intelligence (TKAI) Lab** at the **University of South Florida**.

EndoRetoMaton adapts **Local RetoMaton** to FIGO 2023 endometrial cancer staging. It combines a locally deployed language model with a retrieval automaton built from staging cases. The automaton supplies a next-token distribution that is interpolated with the language model's distribution during generation. Staging knowledge resides in an external datastore that can be updated without retraining the language model.

The surrounding pipeline extracts and processes findings from digitized pathology reports, classifies disease extent, and produces stage assignments with rationales. The repository also includes an optional Claude-based OCR script, retrieval tracing, statistics, and evaluation utilities. **The staging model runs locally; the supplied OCR script uses the Anthropic API.** The accompanying [paper](https://arxiv.org/abs/2612.45919) describes the method, analytical results, evaluation, and error analysis.

**Authors:** Rushitha Santhoshi Mamidala, Adrian Kohut, John Michael Templeton, and Ankur Mali.

## Contents

- [Method overview](#method-overview)
- [Reported results](#reported-results)
- [Experiment configurations](#experiment-configurations)
- [Repository structure](#repository-structure)
- [Setup and experiments](#setup-and-experiments)
- [Analysis and plots](#analysis-and-plots)
- [Data](#data)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)
- [License](#license)

## Method overview

The full **Dual-ERM** configuration uses the estimated extent of disease to select a guideline prompt and a corresponding datastore. The retrieval automaton then guides token generation for the final stage and rationale.

```mermaid
flowchart TD
    A["Digitized pathology report"] --> B["Extract and process findings"]
    B --> C{"Classify disease extent"}
    C -->|Uterus-confined| D["Stages I–II prompt and datastore"]
    C -->|Metastatic| E["Stages III–IV prompt and datastore"]
    D --> F["EndoRetoMaton decoding"]
    E --> F
    G["Molecular classification"] --> F
    F --> H["FIGO 2023 stage and rationale"]
```

This diagram summarizes the method. The released scripts expose OCR, extraction, post-processing, extent classification, and staging as separate steps. The extent-summary helper produces predicted bucket labels; Dual runs use case subsets joined to those predictions and the corresponding datastores. See the [reproduction guide](docs/REPRODUCTION.md) for the implemented interfaces and setup requirements.

## Reported results

Substage accuracy on the **95 held-out TCGA reports**, as reported in the paper and recorded in [the saved test summary](accuracy/jbhi/summary_best_lambda.csv):

| Staging configuration | Language model | With EndoRetoMaton | Retrieval weight in saved summary |
| --- | ---: | ---: | ---: |
| Base: no guideline prompt | 56.84% | 61.05% | 0.30 |
| Unified: full guideline prompt | 89.47% | 91.58% | 0.15 |
| Dual: extent-specific guideline prompts | 90.53% | **92.63%** | 0.15 |

Prediction tables, summaries, and figures from the study are provided in [`accuracy/jbhi/`](accuracy/jbhi/). For new experiments, specify the scoring rule: the released parsers normalize stage strings and accept matches across multiple output fields. See [evaluation details](docs/ANALYSIS.md).

## Experiment configurations

The main staging interface is `run_reto.py`. All configurations use `--do_gen --restage`; add `--retomaton` for retrieval and omit it for the corresponding language-model comparison.

| Configuration | Additional prompt flag | Evaluation cases | Retrieval datastore |
| --- | --- | --- | --- |
| Base | `--base` | Full cohort | Complete knowledge base |
| Unified / Uno | None | Full cohort | Complete knowledge base |
| Dual: uterus-confined | `--confined` | Cases routed to Stages I–II | Confined knowledge base |
| Dual: metastatic | `--metastasis` | Cases routed to Stages III–IV | Metastatic knowledge base |

Use one prompt-selection flag at a time. Dual combines the predictions from two bucket-specific runs. The [reproduction guide](docs/REPRODUCTION.md) provides the full set of commands and explains how to create the routed cohort files from predicted extent.

## Repository structure

| Path | Purpose |
| --- | --- |
| [`claude.py`](claude.py) | Recursively transcribe a directory of report PDFs through the Anthropic API. |
| [`run_pipe.py`](run_pipe.py) | Extract structured findings from digitized report text. |
| [`run_reto.py`](run_reto.py) | Post-process findings, classify disease extent, and run Base, Unified, and Dual staging with optional retrieval. |
| [`run_dstore.py`](run_dstore.py) | Construct response-token datastores, boundary metadata, FAISS indexes, and clusters. |
| [`run_clm.py`](run_clm.py) | Alternative causal language-model evaluation and datastore workflow over complete output text. |
| [`knnlm.py`](knnlm.py), [`retomaton.py`](retomaton.py), [`retomaton_gpu.py`](retomaton_gpu.py) | Datastore storage, distribution interpolation, and retrieval automata. |
| [`run_reto_debug.py`](run_reto_debug.py), [`trace_plot.py`](trace_plot.py) | Single-case trace export and plotting; see the [trace setup requirements](docs/ANALYSIS.md). |
| [`run_stats.py`](run_stats.py), [`retomaton_stats.py`](retomaton_stats.py), [`case_signals.py`](case_signals.py) | Retrieval diagnostics, saved statistics, and token-level plots. |
| [`test/extent.py`](test/extent.py) | Collect extent predictions for joining back to the cohort table. |
| [`test/extract_stage.py`](test/extract_stage.py), [`test/testcm.py`](test/testcm.py) | Re-extract stages from saved responses and compare confusion matrices. |
| [`test/test13.ipynb`](test/test13.ipynb), [`test/test8.ipynb`](test/test8.ipynb) | Exploratory data preparation and analysis notebooks. |
| [`run_gpu.sh`](run_gpu.sh) | Configurable job queue assigning one job at a time to each selected GPU. |
| [`run_augment.py`](run_augment.py), [`data_augmentation.py`](data_augmentation.py) | Knowledge-base augmentation utilities. |
| [`basecase/`](basecase/), [`accuracy/jbhi/`](accuracy/jbhi/) | Prepared knowledge bases and saved study results. |
| [`guidelineExtractors/`](guidelineExtractors/), [`endo.yml`](endo.yml) | Guideline extraction utilities and the exported research environment. |

## Setup and experiments

The research scripts use `openai/gpt-oss-20b`, GPU-enabled PyTorch and FAISS, and a local Transformers modification that exposes beam-reordering indices to the retrieval automaton.

```bash
git clone https://github.com/TKAI-LAB-Mali/endometrialCancer.git
cd endometrialCancer
```

The supplied [`endo.yml`](endo.yml) records Python **3.12.11**, PyTorch **2.8.0+cu126**, Transformers **5.27.1**, and `faiss-gpu-cu12` **1.11.0**. Remove or replace its machine-specific `prefix:` entry before creating the environment:

```bash
conda env create -f endo.yml
conda activate endo
```

The environment export does not include the Transformers source modification, complete report transcriptions, or generated retrieval artifacts. Its CUDA-specific package builds also need an appropriate package source for the target machine. The older `requirements.txt` is not a replacement for this environment export.

Follow the [reproduction guide](docs/REPRODUCTION.md) to:

1. Configure the report-text location and Transformers beam hook, and optionally transcribe PDFs.
2. Extract and post-process findings, then classify disease extent.
3. Build the complete and bucket-specific datastores and FAISS indexes.
4. Join extent predictions to the cohort table and prepare the two Dual subsets.
5. Run Base, Unified, and Dual configurations with and without retrieval.
6. Inspect predictions, traces, and diagnostics using the [analysis guide](docs/ANALYSIS.md).

Datastore sizes depend on the model, tokenizer, and selected knowledge base. Use the token count produced by the datastore build for subsequent commands.

## Analysis and plots

The repository includes tools for stage extraction, confusion matrices, retrieval traces, and per-token diagnostics. A plot can be generated directly from the bundled test results:

```bash
mkdir -p outputs/figures
MPLBACKEND=Agg python3 test/testcm.py \
  accuracy/jbhi/jbhi_test_dual.csv \
  accuracy/jbhi/jbhi_test_dual_reto_0.15.csv \
  --name-a "LLM" --name-b "EndoRetoMaton" \
  --out outputs/figures/dual_confusion_matrix.pdf
```

The [analysis guide](docs/ANALYSIS.md) covers the helpers' input schemas, experiment-specific path settings, stage normalization, trace initialization, and statistics outputs. The GPU launcher also requires the intended jobs, device IDs, and artifact paths to be configured before use.

## Data

The study uses the TCGA uterine corpus endometrial carcinoma cohort, available through the [NCI Genomic Data Commons](https://portal.gdc.cancer.gov/).

[`bibm.csv`](bibm.csv) and [`bibm_test_fin.csv`](bibm_test_fin.csv) contain the supplied cohort tables; the latter contains 95 test cases. The repository includes example material and saved outputs, but does not contain the full set of transcribed reports or prebuilt retrieval datastores. The report and knowledge-base schemas are documented in the [reproduction guide](docs/REPRODUCTION.md#data-and-local-paths).

This is research software. The reported evaluation does not establish clinical readiness; stage assignments require clinical review. Dataset access and pretrained model weights remain subject to their respective terms.

## Citation

If you use this repository, EndoRetoMaton, or the accompanying experimental pipeline, please cite **both EndoRetoMaton and Local RetoMaton**.

### EndoRetoMaton

Rushitha Santhoshi Mamidala, Adrian Kohut, John Michael Templeton, and Ankur Mali. **Guideline-Grounded Neuro-Symbolic Inference for Explainable Endometrial Cancer Staging.** arXiv:2612.45919, 2026. [Paper](https://arxiv.org/abs/2612.45919) · [DOI](https://doi.org/10.48550/arXiv.2612.45919).

```bibtex
@misc{mamidala2026endoretomaton,
  title         = {Guideline-Grounded Neuro-Symbolic Inference for Explainable Endometrial Cancer Staging},
  author        = {Mamidala, Rushitha Santhoshi and Kohut, Adrian and Templeton, John Michael and Mali, Ankur},
  year          = {2026},
  eprint        = {2612.45919},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  doi           = {10.48550/arXiv.2612.45919},
  url           = {https://arxiv.org/abs/2612.45919}
}
```

### Local RetoMaton

Rushitha Santhoshi Mamidala, Anshuman Chhabra, and Ankur Mali. **Rethinking Reasoning in LLMs: Neuro-Symbolic Local RetoMaton Beyond CoT and ICL.** Proceedings of the 19th International Conference on Neurosymbolic Learning and Reasoning, PMLR 284:137–159, 2025. [Published paper](https://proceedings.mlr.press/v284/mamidala25a.html).

```bibtex
@inproceedings{pmlr-v284-mamidala25a,
  title     = {Rethinking Reasoning in {LLMs}: Neuro-Symbolic Local {RetoMaton} Beyond {CoT} and {ICL}},
  author    = {Mamidala, Rushitha Santhoshi and Chhabra, Anshuman and Mali, Ankur},
  booktitle = {Proceedings of The 19th International Conference on Neurosymbolic Learning and Reasoning},
  pages     = {137--159},
  year      = {2025},
  volume    = {284},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v284/mamidala25a.html}
}
```

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff), with EndoRetoMaton as the preferred citation and Local RetoMaton and the original RetoMaton paper as references. Citation requests are academic attribution guidance; they do not add conditions to the software licenses.

## Acknowledgments

This codebase was **modified and extended from the original RetoMaton implementation** in [`neulab/knn-transformers`](https://github.com/neulab/knn-transformers), maintained by **Uri Alon and contributors**. We acknowledge their publicly released implementation of RetoMaton and kNN-based language modeling, which provided the foundation for the retrieval components used here. The Local RetoMaton and EndoRetoMaton adaptations, staging workflow, and domain-specific extensions are developed by TKAI Lab and the project contributors.

The original method is described in **Uri Alon, Frank Xu, Junxian He, Sudipta Sengupta, Dan Roth, and Graham Neubig, “Neuro-Symbolic Language Modeling with Automaton-augmented Retrieval,” ICML 2022, PMLR 162:468–485**. Please also cite [that paper](https://proceedings.mlr.press/v162/alon22a.html) when discussing or directly using the original RetoMaton method.

Several runners derive from Hugging Face Transformers examples. Their original copyright and Apache 2.0 notices are retained. The complete attribution and applicable upstream license texts are recorded in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`licenses/`](licenses/).

## License

**Copyright (c) 2026 Trustworthy Knowledge-Driven Artificial Intelligence (TKAI) Lab.**

TKAI Lab's original contributions and modifications are released under the [MIT License](LICENSE). Incorporated upstream material retains its original copyright and applicable license terms, as detailed in [Third-party notices](THIRD_PARTY_NOTICES.md).

## Contact

For questions about the implementation or reproducibility, open an [issue](https://github.com/TKAI-LAB-Mali/endometrialCancer/issues). Research updates and contact information are available on the [TKAI Lab website](https://tkai-lab-mali.github.io/).

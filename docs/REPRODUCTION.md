# Running the EndoRetoMaton research workflow

This guide covers the released OCR, extraction, datastore, and staging interfaces. The [analysis guide](ANALYSIS.md) covers saved predictions, confusion matrices, traces, and retrieval statistics. Run commands from the repository root in the configured research environment.

## Environment and beam-search integration

[`endo.yml`](../endo.yml) records the authors' Linux/CUDA environment: Python 3.12.11, PyTorch 2.8.0+cu126, Transformers 5.27.1, and `faiss-gpu-cu12==1.11.0`. Remove or replace its machine-specific `prefix:` entry before creating the environment:

```bash
conda env create -f endo.yml
conda activate endo
```

The CUDA-specific PyTorch build may require the appropriate PyTorch package index, which the export does not specify. The older [`requirements.txt`](../requirements.txt) has a different FAISS version and is not an equivalent environment specification. Model-loading paths can request dequantized `openai/gpt-oss-20b` weights; provision memory for that configuration. Clustering uses GPU FAISS.

### Transformers beam hook

The retrieval automaton maintains state for each generation beam. It obtains the selected parent-beam ordering through `transformers.generation.utils.get_retoMaton_beam_idx()`. This custom interface is not installed by the environment export.

Locate the active module:

```bash
python3 -c "import transformers.generation.utils as u; print(u.__file__)"
```

The required module-level interface can be implemented as:

```python
_retomaton_beam_idx = None


def get_retoMaton_beam_idx():
    return _retomaton_beam_idx


def set_retoMaton_beam_idx(value):
    global _retomaton_beam_idx
    _retomaton_beam_idx = None if value is None else value.detach().clone()
```

Reset the stored ordering to `None` at the beginning of each generation call. Publish the selected parent-beam indices after beam selection/reordering and before the next model forward pass. If the corresponding tensor is named `beam_idx`, the integration calls `set_retoMaton_beam_idx(beam_idx)`.

**The insertion point and tensor layout must match the installed Transformers version.** The [original screenshot](../image.png) illustrates the authors' integration; it is not a version-independent patch. Confirm that the exposed ordering matches the retrieval state's flattened beam rows. Reinstalling Transformers can replace a local source modification.

## Data and local paths

### Shared experiment paths

Use a neutral output directory: some legacy helper filters skip paths containing `base` or `reto`.

```bash
MODEL=openai/gpt-oss-20b
CASES=bibm_test_fin.csv
RUN_DIR=outputs/test
DSTORE_DIR=checkpoints/openai/gpt-oss-20b

KB_ALL=basecase/basecasePrompted12112026.csv
KB_CONFINED=basecase/basecasePrompted12112026_confined.csv
KB_METASTATIC=basecase/basecasePrompted12112026_met.csv

mkdir -p "$RUN_DIR/main" "$RUN_DIR/misc" "$DSTORE_DIR"
```

### Cohort manifest

The supplied [`bibm_test_fin.csv`](../bibm_test_fin.csv) contains 95 test cases. Preserve the following column names, including the existing spelling of `Numerical identifer`:

| Column | Role |
| --- | --- |
| `Numerical identifer` | Case identifier. |
| `path` | Relative report directory. |
| `2023 FIGO stage postop` | Reference stage for evaluation. |
| `Molecular analysis of tumor performed? (1=yes, 0=no)` | Molecular testing indicator. |
| `Molecular categorization (0=null, 1=p53, 2=MMRd, 3=NSMP, 4=POLE)` | Molecular category. |

Source reports are available through the [NCI Genomic Data Commons](https://portal.gdc.cancer.gov/). The repository includes example report material and saved study results; complete report transcriptions and built datastores are separate experiment artifacts.

### Optional PDF transcription

[`claude.py`](../claude.py) uses the Anthropic API, with `claude-sonnet-4-6` configured in the script. Configure SDK credentials through `ANTHROPIC_API_KEY`, then pass an existing **directory**:

```bash
python3 claude.py /path/to/report-directory
```

The script recursively finds PDFs, renders their pages, sends page images to the API, and writes a sibling `<PDF-stem>_ocr.txt` for each report. It prompts before processing. The current CLI sets `skip_processed=False`, so rerunning it can overwrite existing transcriptions and repeat API calls. Already digitized reports can be used without running this step.

### Connect transcriptions to extraction

The `--report` branch in [`run_pipe.py`](../run_pipe.py) constructs its input location as `/data/rushitha/cancer/qwen-ocr/` plus the manifest's `path`. Update that fixed root to the directory containing the actual transcriptions, preserving the relative directory structure. `--input_dir` does not override the source root in this branch.

The current finder skips text files when their directory path contains lowercase `claude`, `reto`, `new`, or `lm`. Choose a compatible transcription path or adjust that filter. It selects the first text file found per case, so keep one intended transcription in each case directory.

## 1. Extract findings and classify extent

Extract the staging-relevant findings from the prepared text:

```bash
python3 -u run_pipe.py \
  --model_name_or_path "$MODEL" \
  --train_file "$CASES" \
  --do_gen --report \
  --op_dir "$RUN_DIR"
```

Post-process those findings:

```bash
python3 -u run_reto.py \
  --model_name_or_path "$MODEL" \
  --train_file "$CASES" \
  --do_gen --process_findings \
  --input_dir "$RUN_DIR/main" \
  --op_dir "$RUN_DIR"
```

For Dual experiments, classify the extent of disease:

```bash
python3 -u run_reto.py \
  --model_name_or_path "$MODEL" \
  --train_file "$CASES" \
  --do_gen --extent \
  --input_dir "$RUN_DIR/main" \
  --op_dir "$RUN_DIR/main"
```

The generated case files include `*_key_info.md`, `*_processed_info.md`, and `*_extent.md`. Use `--op_dir` to select the report-output directory; `--output_dir` is a generic training argument and does not replace it.

## 2. Build complete and bucket-specific datastores

`run_dstore.py` tokenizes each knowledge-base `output` and masks the prefix identified by `input`. The `output` field must contain the complete sequence with its input prefix followed by the response. The supplied case files contain this format.

| Knowledge base | Input CSV | Cases | Token count recorded in the authors' instructions |
| --- | --- | ---: | ---: |
| Complete | `basecase/basecasePrompted12112026.csv` | 59 | 83,330 |
| Uterus-confined | `basecase/basecasePrompted12112026_confined.csv` | 26 | 35,414 |
| Metastatic | `basecase/basecasePrompted12112026_met.csv` | 33 | 47,916 |

Build each supplied CSV separately. Their generated text is not simply a byte-for-byte partition of the complete CSV. The token counts above document the authors' setup; use the **`[train] Total eval tokens`** value from each actual build in later commands.

For fresh datastore artifacts:

```bash
build_datastore() {
  python3 -u run_dstore.py \
    --model_name_or_path "$MODEL" \
    --train_file "$1" \
    --output_dir "$DSTORE_DIR" \
    --dstore_dir "$DSTORE_DIR" \
    --do_eval --eval_subset train \
    --save_knnlm_dstore \
    --build_index
}

build_datastore "$KB_ALL"
build_datastore "$KB_CONFINED"
build_datastore "$KB_METASTATIC"
```

Only the complete datastore is needed for Base and Unified experiments. Dual uses the two bucket-specific datastores. The distinct sizes identify the corresponding arrays and indexes in the shared directory.

The boundary writer currently uses `checkpoints/openai/gpt-oss-20b` independently of `--dstore_dir`, so the path above matches it. If another directory is used, update that writer too. Keys, values, index, boundary metadata, and cluster files must refer to the same build. If two custom knowledge bases produce the same token count, use separate artifact directories and aligned boundary paths to avoid filename collisions.

Existing arrays are opened read-only by the saver. Rebuild into fresh artifacts rather than repeating the combined save/evaluate command over existing arrays. For index-only work on matching arrays, omit `--do_eval` and preserve the corresponding model, CSV, and measured size.

Set the three sizes from the build logs, replacing these placeholders with integers:

```bash
DSTORE_SIZE=YOUR_MEASURED_COMPLETE_TOKEN_COUNT
SIZE_CONFINED=YOUR_MEASURED_CONFINED_TOKEN_COUNT
SIZE_METASTATIC=YOUR_MEASURED_METASTATIC_TOKEN_COUNT
```

### Optional clustering

Choose a cluster count no larger than the sampled entry count. Match the CSV and token count to the datastore being clustered:

```bash
NUM_CLUSTERS=1500

cluster_datastore() {
  python3 -u run_dstore.py \
    --model_name_or_path "$MODEL" \
    --train_file "$1" \
    --output_dir "$DSTORE_DIR" \
    --dstore_dir "$DSTORE_DIR" \
    --eval_subset train \
    --dstore_size "$2" \
    --cluster_dstore \
    --num_clusters "$NUM_CLUSTERS" \
    --sample_size "$2"
}

cluster_datastore "$KB_ALL" "$DSTORE_SIZE"
cluster_datastore "$KB_CONFINED" "$SIZE_CONFINED"
cluster_datastore "$KB_METASTATIC" "$SIZE_METASTATIC"
```

`run_clm.py` is an alternative workflow over complete output text. Its datastore size is not interchangeable with the response-token build above.

## 3. Route the Dual evaluation cases

[`test/extent.py`](../test/extent.py) collects `Possible Stage` predictions from the extent files. It produces a two-column summary, **not the complete routed cohort CSVs**. For the test run above, set its source-level paths to:

```python
file_path = "bibm_test_fin.csv"
output_path = "outputs/test/extent_predictions.csv"
scan_path = "outputs/test/main"
```

Then run:

```bash
python3 test/extent.py
```

Review missing, malformed, or ambiguous extent predictions before routing. Join `File` in this summary to `Numerical identifer` in the original cohort and retain every original cohort column. **Route using predicted extent, not the reference stage.** The following example accepts simple major-stage labels and same-bucket ranges, and stops on incomplete or ambiguous routing:

```python
from pathlib import Path
import re
import pandas as pd

root = Path("outputs/test")
cohort = pd.read_csv("bibm_test_fin.csv", dtype=str, keep_default_na=False)
extent = pd.read_csv(root / "extent_predictions.csv", dtype=str, keep_default_na=False)
case_column = "Numerical identifer"
if cohort[case_column].duplicated().any() or extent["File"].duplicated().any():
    raise ValueError("Duplicate case IDs must be resolved before routing.")
if set(cohort[case_column]) != set(extent["File"]):
    raise ValueError("Extent predictions must cover exactly the evaluation cohort.")

def bucket(value):
    match = re.fullmatch(
        r"(?:STAGES?\s*)?(IV|III|II|I|[1-4])"
        r"(?:\s*(?:/|,|&|AND|OR|-|–|—)\s*(IV|III|II|I|[1-4]))?",
        value.strip().upper(),
    )
    if match is None:
        raise ValueError(f"Review the extent label before routing: {value!r}")
    mapping = {"1": "I", "2": "II", "3": "III", "4": "IV"}
    labels = {mapping.get(x, x) for x in match.groups() if x is not None}
    if labels <= {"I", "II"}:
        return "confined"
    if labels <= {"III", "IV"}:
        return "metastatic"
    raise ValueError(f"Extent spans both buckets: {value!r}")

joined = cohort.merge(
    extent[["File", "possible_stage"]],
    left_on=case_column, right_on="File", how="left", validate="one_to_one",
)
routes = joined["possible_stage"].map(bucket)
for name in ["confined", "metastatic"]:
    subset = joined.loc[routes.eq(name), cohort.columns]
    subset.to_csv(root / f"cases_{name}.csv", index=False)
    print(name, len(subset))
```

Run this Python example in the configured environment after collecting the extent summary. Unexpected labels require review; the example deliberately does not infer a bucket from arbitrary explanatory prose. The two subsets should be disjoint and together cover all evaluation cases. Use the output paths below for Dual staging:

```bash
CASES_CONFINED="$RUN_DIR/cases_confined.csv"
CASES_METASTATIC="$RUN_DIR/cases_metastatic.csv"
```

## 4. Run the six staging conditions

Define the shared staging arguments in Bash:

```bash
COMMON=(
  --model_name_or_path "$MODEL"
  --do_gen --restage
  --input_dir "$RUN_DIR/main"
)
```

Use only one of `--base`, `--confined`, and `--metastasis` in each run. The full guideline prompt is the default; there is no `--unified` flag. Removing `--retomaton` is supported for language-model comparisons in **`run_reto.py`**.

### Base: no guideline prompt

```bash
python3 -u run_reto.py "${COMMON[@]}" \
  --train_file "$CASES" --base \
  --op_dir "$RUN_DIR/base_llm"

python3 -u run_reto.py "${COMMON[@]}" \
  --train_file "$CASES" --base --retomaton \
  --dstore_dir "$DSTORE_DIR" --dstore_size "$DSTORE_SIZE" \
  --lmbda 0.3 --k 512 \
  --op_dir "$RUN_DIR/base_erm"
```

### Unified / Uno: full guideline prompt

```bash
python3 -u run_reto.py "${COMMON[@]}" \
  --train_file "$CASES" \
  --op_dir "$RUN_DIR/unified_llm"

python3 -u run_reto.py "${COMMON[@]}" \
  --train_file "$CASES" --retomaton \
  --dstore_dir "$DSTORE_DIR" --dstore_size "$DSTORE_SIZE" \
  --lmbda 0.15 --k 512 \
  --op_dir "$RUN_DIR/unified_erm"
```

### Dual: extent-specific prompts and datastores

Run the two routed subsets with the corresponding prompt flags. Separate output directories avoid concurrent writes to one prediction CSV.

```bash
python3 -u run_reto.py "${COMMON[@]}" \
  --train_file "$CASES_CONFINED" --confined \
  --op_dir "$RUN_DIR/dual_confined_llm"

python3 -u run_reto.py "${COMMON[@]}" \
  --train_file "$CASES_METASTATIC" --metastasis \
  --op_dir "$RUN_DIR/dual_metastatic_llm"

python3 -u run_reto.py "${COMMON[@]}" \
  --train_file "$CASES_CONFINED" --confined --retomaton \
  --dstore_dir "$DSTORE_DIR" --dstore_size "$SIZE_CONFINED" \
  --lmbda 0.15 --k 512 \
  --op_dir "$RUN_DIR/dual_confined_erm"

python3 -u run_reto.py "${COMMON[@]}" \
  --train_file "$CASES_METASTATIC" --metastasis --retomaton \
  --dstore_dir "$DSTORE_DIR" --dstore_size "$SIZE_METASTATIC" \
  --lmbda 0.15 --k 512 \
  --op_dir "$RUN_DIR/dual_metastatic_erm"
```

Combine the confined and metastatic outputs by case identifier when evaluating Dual. Verify unique coverage of the full cohort. The interpolation weights above match the selected settings in the checked-in study summary; reproducing the study also requires the same input text, prompts, model/tokenizer, generated artifacts, and decoding settings.

## Outputs and analysis

| Output | Location |
| --- | --- |
| Extracted findings | `main/<case>_key_info.md` |
| Processed findings | `main/<case>_processed_info.md` |
| Extent prediction | `main/<case>_extent.md` |
| Stage and rationale | `<case>_restage.md` under the staging output directory |
| Language-model prediction table | `perf_llm.csv` |
| Retrieval prediction table | `perf_reto_<lambda>.csv` |

Retrieval runs append `_<lambda>` to `--op_dir`. For example, the Unified retrieval run writes to `outputs/test/unified_erm_0.15`. Existing stage outputs can be skipped by the runner; keep distinct output directories for experiments or deliberately configure its retry behavior.

The generated `Accuracy` field follows the script's matching and normalization rules; it is not automatically a strict exact-final-substage score. The [analysis guide](ANALYSIS.md) explains those rules and the newly included plotting, stage-extraction, trace, and statistics tools.

## GPU job queue

[`run_gpu.sh`](../run_gpu.sh) is a configurable Linux Bash job pool using `flock`. It assigns one job at a time to each GPU listed in `GPUS`, with one visible GPU per worker. Configure `JOBS`, device IDs, log paths, case files, and measured datastore sizes before running it. The checked-in configuration enables one Base retrieval job on GPU 0; it does not launch all six conditions automatically.

After configuration:

```bash
nohup bash run_gpu.sh > run_gpu.out 2>&1 &
```

The script requires a Bash version supporting namerefs and a system with `flock`. It logs individual failures and continues the queue, so inspect job logs rather than treating the final completion message as proof that every run succeeded.

## Experiment records

Record the repository commit, environment, model/tokenizer revisions, knowledge bases, measured datastore sizes, generation settings, routing coverage, and scoring rule with each experiment. Keep generated evaluation outputs separate from the saved study tables in `accuracy/jbhi/`.

`run_reto.py` currently sends task/count completion information to a fixed `ntfy.sh/endo` topic. Configure or remove that notification for the target environment before execution. It is independent of the staging method.

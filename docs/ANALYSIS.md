# Evaluation and retrieval analysis

Run commands from the repository root, using the environment and prepared inputs in the [reproduction guide](REPRODUCTION.md). Generation commands below use its `MODEL`, `CASES`, `RUN_DIR`, `DSTORE_DIR`, and `DSTORE_SIZE` variables. Bucket-specific commands use the prepared `CASES_CONFINED`, `CASES_METASTATIC`, `SIZE_CONFINED`, and `SIZE_METASTATIC` values. Replace token-count placeholders with the sizes of the datastores you built.

The confusion-matrix command below uses the bundled prediction CSVs without running a language model. Retrieval statistics and traces require model inference, processed findings, and matching datastore artifacts.

## Stage extraction and scoring

[test/extract_stage.py](../test/extract_stage.py) scans generated `*_restage.md` files and produces CSVs with these columns:

| Column | Content |
| --- | --- |
| `File` | Case identifier, taken from the first 12 characters of the output filename |
| `Prediction` | Up to three extracted stage fields |
| `Actual stage` | Reference label from the cohort CSV |
| `Predicted stage` | A matching extracted label, when found, or the first extracted label |
| `Accuracy` | Match indicator under the helper's normalization rules |

The cohort CSV must contain `Numerical identifer` and `2023 FIGO stage postop`. Preserve the spelling of these headers.

### Configure the helper before running it

The script has no command-line path options. Its `calculate_perf(out_folder, file_path, output_path, scan_path)` function is called by a configuration loop at the bottom of the file; importing the module also runs that loop. Update that configuration to point to your generated outputs.

| Setting | Current default and role |
| --- | --- |
| `sets` | `[False, True]`: prompt/development cohort, then held-out test cohort |
| `options` | `[2]`: dual retrieval runs; the branches define other output layouts |
| `lmbdas` | `[0.15, 0.3, 0.2, 0.25]` |
| `file_path` | `bibm.csv` for the prompt cohort; `bibm_test_fin.csv` for the test cohort |
| `out_folder` | `accuracy/jbhi` |
| `scan_path`, option 2 | `jbhi_prompt/dual_<lambda>` or `jbhi_test/dual_<lambda>` |
| `output_path`, option 2 | `bibm_dev_dual_reto_<lambda>.csv` or `bibm_test_dual_reto_<lambda>.csv` inside `out_folder` |

The default scan directories are experiment output locations. Configure `scan_path` for one experimental condition and choose a separate output CSV under `outputs/evaluation`, preserving the saved study tables in `accuracy/jbhi`. For Dual, include exactly the two disjoint bucket outputs. Do not scan a parent directory containing Base, Unified, and Dual runs together: that can count multiple outputs for each case. Update the configuration loop accordingly and create the chosen output directory before running:

```bash
mkdir -p outputs/evaluation
python3 test/extract_stage.py
```

### Interpret the helper's metric

The extractor searches the anatomic, molecular-integrated, and FIGO stage fields and accepts a match in any of the first three extracted fields. If an exact match is absent, it removes a trailing `1`, `2`, or `3` from both reference and predicted labels and checks again. Consequently, its `Accuracy` column measures this normalized, any-field agreement; it does not implement strict exact matching of a single final substage prediction.

Files longer than 600 whitespace-separated words are skipped. The printed averages use fixed denominators of 95 test cases or 100 prompt cases, rather than the number of processed files. Review the processed-case count, missing outputs, and label normalization before using these summaries for a different cohort or reporting a metric.

[test/extent.py](../test/extent.py) is a separate helper for extracting the `Possible Stage:` line from `*_extent.md` outputs. Configure its `file_path`, `scan_path`, and `output_path` in the source; the defaults are `bibm.csv`, `bibm_prompt/main`, and `accuracy/extentPrompt0821.csv`. It expects the same case identifier and reference-stage headers and writes `File,possible_stage`. It does not automatically produce the two cohort CSVs needed for bucket-specific generation.

## Confusion matrices from the provided predictions

[test/testcm.py](../test/testcm.py) overlays two confusion matrices. Generate a comparison from the bundled test predictions:

```bash
mkdir -p outputs/figures
MPLBACKEND=Agg python3 test/testcm.py \
  accuracy/jbhi/jbhi_test_dual.csv \
  accuracy/jbhi/jbhi_test_dual_reto_0.15.csv \
  --name-a LLM \
  --name-b EndoRetoMaton \
  --out outputs/figures/dual_confusion_matrix.pdf
```

The default columns are `Actual stage`, `Predicted stage`, and `Accuracy`. Use `--true-col`, `--pred-col`, and `--acc-col` for other names. The first input path must contain `test` or `prompt`, and one of `base`, `unif`, or `dual`; the script uses these substrings to construct the title. An input named only `bibm_test_ins.csv` does not meet that convention.

The plotter removes trailing substage digits `1`–`3`, recomputes agreement from the normalized labels, and prints a warning if that disagrees with the supplied `Accuracy` column. Each CSV is counted separately; the helper does not join cases by identifier or verify that both files cover the same cohort. Confirm coverage before comparing a new pair. `--normalize` requests row proportions; classes with no true examples can produce undefined rows.

## Retrieval statistics

[run_stats.py](../run_stats.py) uses [retomaton_stats.py](../retomaton_stats.py) to record generation statistics and export them as a compressed `.npz`, followed by diagnostic PDFs. It expects `<case identifier>_processed_info.md` files directly under `--input_dir` and the cohort metadata required by the main inference pipeline.

Besides the datastore values, index, and any cluster membership files, statistics require the matching boundary file:

```text
<DSTORE_DIR>/endo_<model_type>_<token_count>_<hidden_dimension>_bounds.pkl
```

The boundary list contains cumulative end positions of datastore examples. The current datastore builder writes this file under the literal directory `checkpoints/openai/gpt-oss-20b`; when using a different datastore directory, place the matching boundary file alongside that datastore. Keep the model, tokenizer, token count, example order, and boundary file consistent.

After preparing those artifacts, a unified statistics run uses:

```bash
LAMBDA=0.15
STATS_ROOT="$RUN_DIR/stats/unified"
mkdir -p "${STATS_ROOT}_${LAMBDA}"

python3 -u run_stats.py \
  --model_name_or_path "$MODEL" \
  --train_file "$CASES" \
  --input_dir "$RUN_DIR/main" \
  --op_dir "$STATS_ROOT" \
  --output_dir "$RUN_DIR/hf_stats" \
  --do_gen --restage --retomaton \
  --dstore_dir "$DSTORE_DIR" \
  --dstore_size "$DSTORE_SIZE" \
  --lmbda "$LAMBDA" --k 512
```

For a confined run, use `CASES_CONFINED`, `SIZE_CONFINED`, and `--confined`; for a metastatic run, use `CASES_METASTATIC`, `SIZE_METASTATIC`, and `--metastasis`. Use a separate `STATS_ROOT` for each. The script appends `_<lambda>` to `--op_dir`, skips existing restaging files unless `--retry` is supplied, and writes `run<timestamp>.npz` when it has collected statistics. Keep `--retomaton` enabled for this workflow: the script calls statistics methods on the retrieval wrapper.

### Plot a saved run

[case_signals.py](../case_signals.py) reads the statistics export and selects the winning beam for a named case. Set `STATS_FILE` to an actual exported `.npz` and `CASE_ID` to an identifier recorded in that run:

```bash
STATS_FILE=/absolute/path/to/exported_run.npz
CASE_ID=YOUR_CASE_IDENTIFIER

MPLBACKEND=Agg python3 case_signals.py "$STATS_FILE" "$CASE_ID" \
  --by neighbor_lead \
  --highlight combined \
  --tokenizer "$MODEL" \
  --out_path "$RUN_DIR/figures/signals"
```

The script creates the output directory and writes `<case identifier>_signals.pdf`. Its input must include the winner-token records, LM and retrieval log probabilities, neighbor distances, search indicators, and case-name metadata produced by the statistics wrapper. Older exports without token probabilities are rejected. `--tokenizer` loads tokenizer files for decoding; it can be omitted when the export already contains decoded token text.

Always specify a valid `--by` value, such as `neighbor_lead`, `combined`, or `doubt`; the current default, `LM+ERM`, is not one of the generated columns. `neighbor_lead` is the retrieval probability minus the base-model probability for the emitted token. `doubt` is `(1 - p_lm) * (1 - p_knn)`, and `combined` averages it over a centered 20-step window, excluding step zero. These are descriptive retrieval signals, not calibrated probabilities of an incorrect clinical stage. Missing candidate probabilities are filled with zero when constructing these signals.

Optional positional start and end steps select a span **including both endpoints**. Use `all` in place of the case identifier to process all cases. `--wordcloud` additionally requires the `wordcloud` package and creates PDF word clouds. The current signals figure displays only steps up to 2000, although window selection can use the full saved sequence. For one case, the command also prints the generated text in selected windows.

## Token-level retrieval traces

[run_reto_debug.py](../run_reto_debug.py) and [trace_plot.py](../trace_plot.py) use a separate JSON trace format. The trace producer is a single-case debugging script and needs the preparation below before its launch command is usable.

### Required initialization and artifacts

1. Complete the beam-index integration in the reproduction guide and prepare the matching datastore and boundary file described above.
2. In the existing `if knn_args.retomaton` initialization block of `run_reto_debug.py`, move `knn_wrapper.debug = True` **before** `knn_wrapper.load_retomaton()`. The current source uses the opposite order; boundaries are loaded only when debug mode is already enabled:

   ```python
   knn_wrapper.debug = True
   knn_wrapper.load_retomaton()
   ```

3. Create `<op_dir>/retoexample_<lambda>` before launching. JSON export occurs before the result-writing function creates output directories.

The initialization order must be corrected in the trace producer before use. The script currently exits after the first processed case and skips cases with an existing restaging output unless `--retry` is supplied. Use a single-row cohort CSV, retaining all required headers, when selecting a particular case.

The trace producer's prompt selection differs from `run_reto.py` and `run_stats.py`:

| Trace producer option | Selected prompt |
| --- | --- |
| `--confined` | Confined/early-stage prompt |
| No bucket flag | Metastatic/advanced-stage prompt |
| `--metastasis` or `--base` | Unsupported arguments |

There is no selectable unified prompt in this debugging script: its general `STAGING` prompt constant is not used by `load_keyinfo()`.

After the initialization change and artifact preparation, a confined trace invocation is:

```bash
LAMBDA=0.15
TRACE_ROOT="$RUN_DIR/traces/confined"
mkdir -p "$TRACE_ROOT/retoexample_${LAMBDA}"

python3 -u run_reto_debug.py \
  --model_name_or_path "$MODEL" \
  --train_file "$CASES_CONFINED" \
  --input_dir "$RUN_DIR/main" \
  --op_dir "$TRACE_ROOT" \
  --output_dir "$RUN_DIR/hf_trace" \
  --do_gen --restage --confined --retomaton \
  --dstore_dir "$DSTORE_DIR" \
  --dstore_size "$SIZE_CONFINED" \
  --lmbda "$LAMBDA" --k 512
```

For a metastatic case, use `CASES_METASTATIC` and `SIZE_METASTATIC`, select a separate trace output root, create its `retoexample_<lambda>` directory, and omit `--confined`. Do not add `--metastasis`. The JSON is written to `<TRACE_ROOT>/retoexample_<lambda>/<case identifier>_trace.json`. Keep `--retomaton` enabled; trace export calls retrieval-wrapper methods unconditionally.

### Trace format and plotting

| JSON field | Content |
| --- | --- |
| `response_tokens` | Individually decoded generated tokens, including any generated reasoning and final-answer sections |
| `steps` | One entry per response token, with `n_neighbors`, retained `hits`, and `dropped` candidates |
| `hits` / `dropped` | Lists of `{example, offset}` pairs referring to zero-based datastore example and token positions |
| `examples` | Entries with `id`, `length`, and decoded `tokens`; unused examples have `tokens: null` |

The debug snapshots retain at most ten matching and ten dropped candidates per step. `n_neighbors` can therefore exceed the length of `hits`. These records do not contain the full neighbor distribution or an explicit cluster-state transition graph. The plot identifies runs from consecutive response steps and consecutive offsets within the same example.

Set `CASE_ID` to the exported case and choose a token interval within its response:

```bash
TRACE_JSON="$TRACE_ROOT/retoexample_${LAMBDA}/${CASE_ID}_trace.json"
mkdir -p "$RUN_DIR/figures"

python3 trace_plot.py "$TRACE_JSON" \
  --start 0 --end 30 \
  --max-examples 5 \
  --panels B C \
  -o "$RUN_DIR/figures/retrieval_trace.pdf"
```

Here, `--start` is zero-based and inclusive, while `--end` is exclusive. Panel A colors response tokens by retrieved example; panel B displays datastore offsets; panel C expands selected runs with available example text. Omitting `--panels` includes all three. The script writes PDF output, including when another filename extension is supplied.

## Exploratory notebooks

| Notebook | Contents and prerequisites |
| --- | --- |
| [test/test8.ipynb](../test/test8.ipynb) | Confusion-matrix and classification-summary experiments using saved prediction CSVs; includes historical paths and both older and current column names. |
| [test/test13.ipynb](../test/test13.ipynb) | Attribution figures, corpus preparation, and trace-viewer experiments. Attribution cells expect external explanation JSON records with `chunk` and `value`, or a CSV with `Feature` and `ATMAN score`. |

Review the source paths and run the cells relevant to the intended analysis. These notebooks rely on local experiment artifacts and execution state. The latter also contains dataset-writing and external-notification cells; those are separate operations from plotting. The standalone helpers above provide the documented analysis entry points.

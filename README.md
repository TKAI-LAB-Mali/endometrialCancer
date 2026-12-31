This repository contains the official implementation for the paper
"Guideline-Grounded Neuro-Symbolic Inference for Explainable Endometrial Cancer Staging".

📄 Paper: https://arxiv.org/abs/2612.45919


Data:
TCGA uterine cancer cohort available at https://portal.gdc.cancer.gov/

Environment setup:
Requires Python 3.12.11
```
conda env create -f my_conda.yaml
```

EndoRetoMaton requires beam order to be fectehd from the transformers environment
File to be modified: 
1. Add the below functions (after the import statements)

    ```
    def get_retoMaton_beam_idx():
        return retoMaton_beam_idx

    def set_retoMaton_beam_idx(val):
        global retoMaton_beam_idx
        retoMaton_beam_idx = val.clone().detach()
    ```
2. The beam order is set in the _beam_search() function:
    ```
    set_retoMaton_beam_idx(beam_idx)
    ```
    ![The setter call goes here](image.png)



Augment a dataset:
```
MODEL=openai/gpt-oss-20b
python3 -u run_augment.py --model_name_or_path ${MODEL} --train_file  basecase/basecasePrompted12112026.csv --do_gen --restage --eval_subset train
```

To run an evaluation pass: 
```
MODEL=openai/gpt-oss-20b

python3 -u run_dstore.py --model_name_or_path ${MODEL} --train_file basecase/basecasePrompted12112026.csv --output_dir checkpoints/${MODEL} --do_eval --eval_subset train
```

To build a datstore with FAISS indexing for the extracted text run
```
MODEL=openai/gpt-oss-20b

python3 -u run_dstore.py --model_name_or_path ${MODEL} --train_file basecase/basecasePrompted12112026.csv --output_dir checkpoints/${MODEL} --do_eval --eval_subset train --dstore_dir checkpoints/${MODEL} --build_index
```


Make a note of the datastore size from this step.
1. Unified EndoRetoMaton - `83330` tokens
2. Bucket 1 (Uterus Confined) - `35414` tokens
3. Bucket 2 (Metastasized) - `47916` tokens

Note: To obtain Bucket 1 and 2 cases we segregated the `basecasePrompted12112026.csv` by stage and build respective index and clusters.

To cluster the datastore run 
```
MODEL=openai/gpt-oss-20b

python3 -u run_dstore.py --model_name_or_path ${MODEL} --train_file basecase/basecasePrompted12112026.csv --output_dir checkpoints/${MODEL} --eval_subset train --dstore_dir checkpoints/${MODEL} --dstore_size 83330 --cluster_dstore --num_clusters 1500 --sample_size 83330 
```

To digitize TCGA report:
```
python claude.py path_to_pdf
```

To extract the key findings from a digitized pathology report:
```
python3 -u run_pipe.py --model_name_or_path ${MODEL} --train_file 'bibm_test_fin.csv' --output_dir 'output_test' --do_gen --report
```

Post-processing the extraciton to derive myometrial invasion status, handling LVSI status, pelvic and extra pelvic peritoneal metastases
```
python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file 'bibm_test_fin.csv' --do_gen --process_findings --input_dir output_test/main --op_dir output_test
```

To classify based on extent:
```
python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file 'bibm_test_fin.csv' --do_gen --extent --op_dir output_test/main --input_dir output_test/main
```

To generate stage using EndoRetoMaton:

For LLM only generation remove `--retomaton` flag.
```
#baseline
python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file bibm_test_fin.csv --do_gen --restage --op_dir output_test/base --input_dir output_test/main --retomaton --dstore_size 83330 --dstore_dir checkpoints/${MODEL} --lmbda 0.25 --k 512 --base


#Uno:
python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file bibm_test_fin.csv --do_gen --restage --op_dir output_test/uno --retomaton --dstore_size 83330 --dstore_dir checkpoints/${MODEL} --lmbda 0.15 --k 512 --input_dir output_test/main


# Dual:
"python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file 'bibm_test_fin_met_0821.csv' --do_gen --restage --op_dir output_test/dual_llm --metastasis --input_dir output_test/main --retomaton --dstore_size 47916 --dstore_dir checkpoints/${MODEL} --lmbda 0.15 --k 512
"python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file 'bibm_test_fin_conf_0821.csv' --do_gen --restage --op_dir output_test/dual_llm --confined --input_dir output_test/main --retomaton --dstore_size 35414 --dstore_dir checkpoints/${MODEL} --lmbda 0.15 --k 512

```

To rerun stage extraction:
```
python test/extract_stage.py
```

To create confusion matrices: (compares 2 stage extraction CSVs)
```
python test/testcm.py accuracy/all/bibm_test_ins.csv accuracy/all/bibm_test_ins_reto_0.15.csv --name-a "LLM" --name-b "Endo-RetoMaton" --out accuracy/all/testDualCMv2.pdf
```

To create a comparison bar plot: (Compares all methods. For EndoRetoMaton based runs picks the best accuracy among lambda)
```
python test/barplot_compar.py
```

To capture the trace traversal:

```
"python3 -u run_reto_debug.py --model_name_or_path ${MODEL} --train_file 'bibm_test_fin_met_0821.csv' --do_gen --restage --op_dir output_test/dual_llm --metastasis --input_dir output_test/main --retomaton --dstore_size 47916 --dstore_dir checkpoints/${MODEL} --lmbda 0.15 --k 512
"python3 -u run_reto_debug.py --model_name_or_path ${MODEL} --train_file 'bibm_test_fin_conf_0821.csv' --do_gen --restage --op_dir output_test/dual_llm --confined --input_dir output_test/main --retomaton --dstore_size 35414 --dstore_dir checkpoints/${MODEL} --lmbda 0.15 --k 512
```
Then plot the dstore trace between `start` and `end` tokens of the output:
Provide the json from captured trace
```
python trace_plot.py sample_path_to_json/TCGA-AP-A0LQ_trace.json --start 850 --end 875 --max-examples 5 -o figure.pdf --panels B C
```

To capture retrieval statistics:
Outputs stats in a `.npz`

```
python3 -u run_stats.py --model_name_or_path ${MODEL} --train_file 'bibm_test_fin_met_0821.csv' --do_gen --restage --op_dir stats/dual --retomaton --dstore_size 47916 --metastasis --dstore_dir checkpoints/${MODEL} --lmbda 0.15 --k 512 --input_dir jbhi_test/main"
python3 -u run_stats.py --model_name_or_path ${MODEL} --train_file 'bibm_test_fin_conf_0821.csv' --do_gen --restage --op_dir stats/dual --confined --retomaton --dstore_size 35414 --dstore_dir checkpoints/${MODEL} --lmbda 0.15 --k 512 --input_dir jbhi_test/main"
```
Then plot the peaks based on `doubt` and `neighbor led generation` scores:

```
python case_signals.py jbhi_stats/with_ins_reto_0.15/run2026-12-08_19:59:55.npz TCGA-BG-A0M2 --by neighbor_lead --highlight combined --tokenizer openai/gpt-oss-20b --out_path jbhi_stats/with_ins_reto_0.15
```
`--wordcloud` for the wordcloud of frequently unsupported tokens and neighbor_led tokens


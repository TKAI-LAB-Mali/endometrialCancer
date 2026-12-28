#!/usr/bin/env python
# coding=utf-8
# Copyright 2020 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Fine-tuning the library models for causal language modeling (GPT, GPT-2, CTRL, ...) on a text file or a dataset.

Here is the full list of checkpoints on the hub that can be fine-tuned by this script:
https://huggingface.co/models?filter=causal-lm
"""
# You can also adapt this script on your own causal language modeling task. Pointers for this are left as comments.

import itertools
import logging
import math
import os
import re
import datetime
import glob
import time
import pandas as pd
    
import sys
from dataclasses import dataclass, field
from typing import Optional

import torch
from torch.utils.data import Dataset

import datasets
from datasets import load_dataset
from tqdm import tqdm
import csv

import transformers
from transformers import (
    CONFIG_MAPPING,
    MODEL_FOR_CAUSAL_LM_MAPPING,
    AutoConfig,
    Mxfp4Config, 
    GptOssForCausalLM,
    AutoModelForCausalLM,
    GptOssConfig,
    AutoTokenizer,
    HfArgumentParser,
    TrainingArguments,
    set_seed,
    pipeline,
)
from transformers.testing_utils import CaptureLogger
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils import check_min_version
from transformers.utils.versions import require_version

from knnlm import KNNWrapper, KNNSaver, KEY_TYPE, DIST
from retomaton import RetomatonWrapper

# Will error if the minimal version of Transformers is not installed. Remove at your own risks.
check_min_version("4.11.0.dev0")
require_version("datasets>=1.8.0", "To fix: pip install -r examples/pytorch/language-modeling/requirements.txt")
logger = logging.getLogger(__name__)


MODEL_CONFIG_CLASSES = list(MODEL_FOR_CAUSAL_LM_MAPPING.keys())
MODEL_TYPES = tuple(conf.model_type for conf in MODEL_CONFIG_CLASSES)

padding_index = -100

@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune, or train from scratch.
    """

    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "The model checkpoint for weights initialization."
            "Don't set if you want to train a model from scratch."
        },
    )
    do_gen: bool = field(
        default=False,
        metadata={"help": "Generation"},
    )
    model_type: Optional[str] = field(
        default=None,
        metadata={"help": "If training from scratch, pass a model type from the list: " + ", ".join(MODEL_TYPES)},
    )
    config_overrides: Optional[str] = field(
        default=None,
        metadata={
            "help": "Override some existing default config settings when a model is trained from scratch. Example: "
            "n_embd=10,resid_pdrop=0.2,scale_attn_weights=false,summary_type=cls_index"
        },
    )
    config_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
    )
    tokenizer_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Where do you want to store the pretrained models downloaded from huggingface.co"},
    )
    use_fast_tokenizer: bool = field(
        default=True,
        metadata={"help": "Whether to use one of the fast tokenizer (backed by the tokenizers library) or not."},
    )
    model_revision: str = field(
        default="main",
        metadata={"help": "The specific model version to use (can be a branch name, tag name or commit id)."},
    )
    use_auth_token: bool = field(
        default=False,
        metadata={
            "help": "Will use the token generated when running `transformers-cli login` (necessary to use this script "
            "with private models)."
        },
    )

    def __post_init__(self):
        if self.config_overrides is not None and (self.config_name is not None or self.model_name_or_path is not None):
            raise ValueError(
                "--config_overrides can't be used in combination with --config_name or --model_name_or_path"
            )

class ListDataset(Dataset):
    def __init__(self, original_list):
        self.original_list = original_list
    def __len__(self):
        return len(self.original_list)

    def __getitem__(self, i):
        return self.original_list[i]

@dataclass
class DataTrainingArguments:
    """
    Arguments pertaining to what data we are going to input our model for training and eval.
    """
    input_dir: Optional[str] = field(default=None, metadata={"help": "The input folder for pdf path report lookup (a text file)."})
    op_dir: Optional[str] = field(default=None, metadata={"help": "The output folder to write the result."})
    train_file: Optional[str] = field(default=None, metadata={"help": "The input training data file (a text file)."})
    block_size: Optional[int] = field(
        default=None,
        metadata={
            "help": "Optional input sequence length after tokenization. "
            "The training dataset will be truncated in block of this size for training. "
            "Default to the model max input length for single sentence inputs (take into account special tokens)."
        },
    )
    overwrite_cache: bool = field(
        default=False, metadata={"help": "Overwrite the cached training and evaluation sets"}
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "The number of processes to use for the preprocessing."},
    )
    keep_linebreaks: bool = field(
        default=True, metadata={"help": "Whether to keep line breaks when using TXT files or not."}
    )
    stride: int = field(default=512)
    patience: int = field(default=None)
    prompt: str = field(default=None)

    report: bool = field(
        default=False, metadata={"help": "Input type Pathology report, task extract key info"}
    )
    evidence: bool = field(
        default=False, metadata={"help": "Input type key information -> key_info + evidence"}
    )
    process_findings: bool = field(
        default=False, metadata={"help": "Input type key information -> Processed info"}
    )
    old_stage: bool = field(
        default=False, metadata={"help": "provides rationale for old stage."}
    )
    restage: bool = field(
        default=False, metadata={"help": "Input type key information -> FIGO 2023 stage"}
    )
    recommend: bool = field(
        default=False, metadata={"help": "Input type FIGO 2023 stage -> treatment recommendation"}
    )
    retry: bool = field(
        default=False, metadata={"help": "retry step"}
    )

    def __post_init__(self):
        if self.train_file is None and self.input_dir is None:
            raise ValueError("Need either a dataset name or a folder.")
        else:
            if self.train_file is not None:
                extension = self.train_file.split(".")[-1]
                assert extension in ["csv", "json", "txt"], "`train_file` should be a csv, a json or a txt file."


@dataclass
class KNNArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune, or train from scratch.
    """
    knn: bool = field(default=False)
    knn_gpu: bool = field(default=True)
    dstore_size: int = field(default=None, metadata={"help": "The size of the dstore."})
    knn_keytype: KEY_TYPE.from_string = field(default=KEY_TYPE.last_ffn_input)
    save_knnlm_dstore: bool = field(default=False)
    dstore_dir: str = field(default="checkpoints")
    knn_sim_func: DIST.from_string = field(default=DIST.l2)
    lmbda: float = field(default=0.25)
    k: int = field(default=1024)
    knn_temp: float = field(default=1.0)
    # Args for building the faiss index:
    build_index: bool = field(default=False)
    # faiss_index: str = field(default="checkpoints/index")
    ncentroids: int = field(default=4096)
    code_size: int = field(default=64)
    probe: int = field(default=32)
    num_keys_to_add_at_a_time: int = field(default=1000000)
    move_dstore_to_mem: bool = field(default=True)
    no_load_keys: bool = field(default=True)
    recompute_dists: bool = field(default=False)

    ## RetoMaton args:
    retomaton: bool = field(default=False)
    cluster_dstore: bool = field(default=False)
    no_pointer: bool = field(default=False)
    min_knns: int = field(default=1)
    max_knns: int = field(default=1024)
    num_clusters: int = field(default=500000)
    sample_size: int = field(default=20000000)
    members: str = field(default=None)

def main():
    # See all possible arguments in src/transformers/training_args.py
    # or by passing the --help flag to this script.
    # We now keep distinct sets of args, for a cleaner separation of concerns.

    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments, KNNArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        # If we pass only one argument to the script and it's the path to a json file,
        # let's parse it to get our arguments.
        model_args, data_args, training_args, knn_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args, knn_args = parser.parse_args_into_dataclasses()

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    log_level = training_args.get_process_log_level()
    # logger.setLevel(log_level)
    logger.setLevel(logging.INFO)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # Log on each process the small summary:
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
        + f"distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
    )
    # logger.info(f"Training/evaluation parameters {training_args}")
    # logger.info(f"kNN parameters {knn_args}")

    # Detecting last checkpoint.
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir) and training_args.do_train and not training_args.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
            raise ValueError(
                f"Output directory ({training_args.output_dir}) already exists and is not empty. "
                "Use --overwrite_output_dir to overcome."
            )
        elif last_checkpoint is not None and training_args.resume_from_checkpoint is None:
            logger.info(
                f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
            )

    # Set seed before initializing model.
    set_seed(training_args.seed)

    config_kwargs = {
        "cache_dir": model_args.cache_dir,
        "revision": model_args.model_revision,
        "use_auth_token": True if model_args.use_auth_token else None,
    }
    if model_args.config_name:
        config = AutoConfig.from_pretrained(model_args.config_name, **config_kwargs)
    elif model_args.model_name_or_path:
        config = AutoConfig.from_pretrained(model_args.model_name_or_path, **config_kwargs)
    else:
        config = CONFIG_MAPPING[model_args.model_type]()
        logger.warning("You are instantiating a new config instance from scratch.")
        if model_args.config_overrides is not None:
            logger.info(f"Overriding config: {model_args.config_overrides}")
            config.update_from_string(model_args.config_overrides)

    tokenizer_kwargs = {
        "cache_dir": model_args.cache_dir,
        "use_fast": model_args.use_fast_tokenizer,
        "revision": model_args.model_revision,
        "use_auth_token": True if model_args.use_auth_token else None,
    }
    if model_args.tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_name, **tokenizer_kwargs)
    elif model_args.model_name_or_path:
        tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, **tokenizer_kwargs)
    else:
        raise ValueError(
            "You are instantiating a new tokenizer from scratch. This is not supported by this script."
            "You can do it from another script, save it, and load it from here, using --tokenizer_name."
        )
    
    tokenizer.padding_side = "left"

    if model_args.model_name_or_path:
        model = GptOssForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            from_tf=bool(".ckpt" in model_args.model_name_or_path),
            device_map= "auto",
            low_cpu_mem_usage=True,
            config=config,
            # quantization_config=Mxfp4Config(dequantize=True),
            # torch_dtype=torch.bfloat16,   
            cache_dir=model_args.cache_dir,
            revision=model_args.model_revision,
            use_auth_token=True if model_args.use_auth_token else None,
        )
        # cfg = GptOssConfig.from_pretrained(model)
        # print(f"cfg: {cfg.quantization_config}")
    else:
        model = GptOssForCausalLM.from_config(config)
        n_params = sum(dict((p.data_ptr(), p.numel()) for p in model.parameters()).values())
        logger.info(f"Training new model from scratch - Total size={n_params/2**20:.2f}M params")

    model.resize_token_embeddings(len(tokenizer))
    logger.info(f'Model assigned to {model.device}')
    logger.info(model.hf_device_map)
    # for name, module in model.named_modules():
    #     print(name, ":", module)
    # print(model.base_model.layers)
    # last_layer_device = model.hf_device_map['model.layers.'+str(len(model.base_model.layers)-1)]
    # print(last_layer_device)

    # Injecting KNN
    dimension = model.config.hidden_size
    knn_wrapper = None
    knn_args.seed = training_args.seed

    # since this will be pickled to avoid _LazyModule error in Hasher force logger loading before tokenize_function
    tok_logger = transformers.utils.logging.get_logger("transformers.tokenization_utils_base")

    
    RELAY_KEY_INFO_NEW="""<|start|>system<|message|>You are an expert medical information extraction model specializing in gynecologic oncology.
Reasoning: low
Valid channels: analysis, final. Channel must be included for every message.<|end|>

<|start|>developer<|message|>Your task is to analyze uterine (endometrial) cancer pathology reports and extract only the specific pathologic and molecular features listed below.
You have already analyzed and extracted features from first few pages of the report.
Now, I will provide the remaining pages, which may contain new information or clarifications that modify, refine, or complete the existing extracted fields listed below.
Respond strictly in the given Markdown structure. Do not restate the report or add commentary.

Instructions:
1. Focus on the diagnosis section for findings and gather evidence from other sections.
2. If the supporting context is same as the findings, only add the section of page details.
3. If some supporting context is already captured, always append new supporting context when found.
4. Donot capture any TNM and FIGO staging information.
5. Then review the previously extracted information and populate any missing fields using the newly identified findings.
6. Preserve previously extracted values and supporting context.
7. If additional patient-specific details are found for an already populated field, append the details in the repsective field without removing the original information.
8. If contradictory patient-specific findings are identified, do not overwrite existing values. Append the contradiction under the appropriate field.
9. For every extrauterine metastatic lesion, preserve all reported details, including the organ/site, laterality (left/right/bilateral), whether it is metastatic, and the exact tissue layer involved.
10. Never infer a deeper tissue layer or extent of invasion.
11. When uncertain between serosal and mucosal involvement, use only the explicit wording in the pathology report and never infer mucosal involvement from serosal, peritoneal, or soft tissue involvement.
12. Preserve whether involvement represents a metastatic deposit, direct extension, surface implant, or parenchymal invasion.
13. Uterine Serosal Involvement Status refers ONLY to involvement of the uterine serosa (outer surface of the uterus). Do not populate this field using serosal involvement of the ovary, bowel, bladder, or any other organ.
14. Mention any key information not already captured under the heading **Other important information**.
<|end|>

<|start|>user<|message|>**Input Pathology Report:**
---
{report}
---

"""
    GATHER_EVIDENCE = """<|start|>system<|message|>You are an expert medical information extraction assistant specializing in gynecologic oncology.
Reasoning: low
Valid channels: analysis, final. Channel must be included for every message.<|end|>

<|start|>developer<|message|>Your task is to analyze uterine (endometrial) cancer pathology reports. Given the key clinical findings, extract the supporting context from the report.
Respond strictly in the given Markdown structure.

Instructions:
1. Extract only information explicitly documented in the report.
2. Do not infer, assume, or calculate findings that are not directly supported by the text.
3. Follow the same order as the key findings and provide the supporting context for each finding.
4. If the supporting context is same as the findings, only add the section of page details.
4. If some supporting context is already captured, always append the supporting context.
5. If there is no evidence simply do nothing and restate the key findings and precaptured supporting context as is.
6. The reports are chunked for easy of processing. 


Output Format
---
### Key Findings from Pathology Report

**Histological Type:**  
    (Finding)
    (Supporting context and section if available)

**Histological Grade(FIGO):**  
    (Finding)
    (Supporting context and section if available)

and soon.
---
<|end|>

<|start|>user<|message|>**Input Pathology Report:**
---
{report}
---

"""

    KEY_INFO="""<|start|>system<|message|>You are an expert medical information extraction model specializing in gynecologic oncology.
Reasoning: low
Valid channels: analysis, final. Channel must be included for every message.<|end|>

<|start|>developer<|message|>Your task is to analyze uterine (endometrial) cancer pathology reports. Extract the specific pathologic and molecular features listed below along with the supporting context from the report.
Respond strictly in the given Markdown structure.

Instructions:
1. Focus on the diagnosis section for findings and gather evidence from other sections.
2. If the supporting context is same as the findings, only add the section of page details.
3. If some supporting context is already captured, always append the supporting context.
4. Donot capture any TNM and FIGO staging information.
5. Fill every heading and subheading with the specific information mentioned in the report.
6. For every extrauterine metastatic lesion, preserve all of the following whenever reported: organ/site, laterality (left/right/bilateral), whether it is metastatic, and the exact tissue layer involved.
7. Never infer a deeper tissue layer or extent of invasion.
8. When uncertain between serosal and mucosal involvement, prefer the explicit wording in the pathology report rather than inference.
9. Preserve whether involvement represents a metastatic deposit, direct extension, surface implant, or parenchymal invasion.
10. Uterine Serosal Involvement Status refers ONLY to involvement of the uterine serosa (outer surface of the uterus).
11. If a detail is not mentioned, write "Not reported."
12. Mention any key information **not already captured** at the end with the heading "Other important information".
13. Maintain the same headings and indentation style.

Output Format
---
### Key Findings from Pathology Report

**Histological Type:**  
(Supporting context and section if available)
**Histological Grade(FIGO):**  
(Supporting context and section if available)

**Myometrial Invasion status:** 
- Invasion thickness:
- Wall thickness:
- Percentage
(Supporting context and section if available)

**Lymphovascular Space Invasion (LVSI) Status:**  
(Supporting context and section if available)

**Cervical Stromal Invasion Status:**  
(Supporting context and section if available)

**Adnexal Involvement Status:**  
(Supporting context and section if available)

**Uterine Serosal Involvement Status:**
(Supporting context and section if available)

**Lymph Node Metastasis:**  
- Pelvic: 
- Pariaortic: 
- Extra-abdominal:
- Intra-abdominal:
(Supporting context and section if available)

**Molecular Classification:**  
- DNA polymerase epsilon (POLE) mutated:
- Mismatch repair deficient:
- Copy number high/p53 abnormal:
- Copy number low/no specific molecular profile.
(Supporting context and section if available)

Metastasis:
- Vagina:
- Parametria:
- Bladder:
  - Metastatic involvement:
  - Tissue involved:
  - Mucosal involvement: 
  - Exact wording
- Intestine:
  - Site:
  - Metastatic involvement:
  - Tissue involved:
  - Mucosal involvement: 
  - Exact wording
- Bowel
  - Site:
  - Metastatic involvement:
  - Tissue involved:
  - Mucosal involvement: 
  - Exact wording
- Lungs:
- Liver:
- Brain:
- Bone:
(Supporting context and section if available per metastic site)

- Pelvic Peritoneal metastasis: (Present/Absent/Not reported)
  - Supporting site(s): (inferred from metastatsis section)
  - Tissue layer involved:
  - Exact wording
(Supporting context and section if available)

- Extrapelvic Peritoneal Metastasis:
  - Supporting site(s): (inferred from metastatsis section)
  - Tissue layer involved:
  - Exact wording
(Supporting context and section if available)

Other important information:
---
<|end|>

<|start|>user<|message|>**Input Pathology Report:**
---
{report}
---
<|end|>
<|start|>assistant<|channel|>analysis<|message|>
"""

    IMP_FINDINGS = '''<|start|>system<|message|>You are a gynecologic oncology data assistant. Given extracted findings from an endometrial cancer report, your task is derive myometrial invasion percentage, LVSI extent, pelvic and extra-pelvic peritoneal metastasis if not already stated.
Knowledge cutoff: 2026-2023
Current date: {cur_date}
Reasoning: medium
Valid channels: analysis, final. Channel must be included for every message.<|end|>

<|start|>developer<|message|>Given key clinical findings from a uterine cancer pathology report, retain the important details and derive based on the instructions:

1. Maintain the same headings and indentation style.
2. Do not add additional headings.
3. Fields that are not reported can be ommitted.
4. If a finding is not identified, it is a negative and should be kept as is.
5. State the valid fields verbatim and do not add any commentary or interpretation.
6. Maintain the same headings and indentation style.
7. Do not change the reported hystological type but append the aggressiveness.
8. Non-aggressive histological types are composed of low-grade (grades 1 and 2) Endometrioid carcinoma (EEC).
9. Aggressive histological types are composed of high-grade EECs (grade 3), serous carcinoma (SC~), clear cell carcinoma (CCC), mixed carcinoma (MC), undifferenti-ated carcinoma (UC), carcinosarcoma (CS), other unusual types,such as mesonephric-like and gastrointestinal mucinous type carcinomas.
10. If there are multiple cancers reported, idicate aggressiveness based on the higher risk cancer.
11. Substantial LVSI may be stated as present, identified, angiolymphatic invasion, multifocal, multifoci, substantial, extensive, diffuse or massive. Add '- subtantial' to LVSI field.
12. Focal LVSI may be stated as probable. Add '- focal' to LVSI field.
13. Metastasis can be through direct extension, lymphatic or transcoelomic spread. The mode of spread does not need to be specified but the involved site should be mentioned under the appropriate heading.
14. If the omentum is involved by carcinoma, then it represents extra-pelvic peritoneal disease and should be captured under a metastasis.
15. Metastatic deposits, implants, or nodules on the serosa/peritoneal surface of pelvic organs (e.g., sigmoid serosa, bladder serosa, rectal serosa, cul-de-sac, pelvic sidewall) should be recorded as Pelvic Peritoneal Metastasis.
16. Based on the organs involved indicate the pelvic and extra-pelvic peritoneal meastases in detail.
17. Do not ommit 'Other important information' unless it's already stated in the named fields.

<|end|>

<|start|>user<|message|>
Key clinical findings:
{key_features}
<|end|>
<|start|>assistant<|channel|>analysis<|message|>
'''

    OLD_STAGE = """<|start|>system<|message|>You are a clinical reasoning model specialized in gynecologic oncology. 
Knowledge cutoff: 2023-2018
Current date: {cur_date}
Reasoning: low
Valid channels: analysis, final. Channel must be included for every message.<|end|>

<|start|>developer<|message|>Given key clinical features extracted from a uterine cancer pathology report and an oncologist-assigned FIGO 2018 stage, provide a concise clinical rationale explaining how the reported findings support the assigned stage.

Use the FIGO 2018 staging system definitions below when forming the rationale.

Stage I Tumor confined to the corpus uteri. Stage IA No or less than half myometrial invasion. Stage IB Invasion equal to or more than half of the myometrium. Stage II Tumor invades cervical stroma, but does not extend beyond the uterus. Stage III Local and/or regional spread of the tumor. Positive cytology has to be reported separately without changing the stage. Stage IIIA Tumor invades the serosa of the corpus uteri and/or adnexae. Stage IIIB Vaginal involvement and/or parametrial involvement. Stage IIIC Metastases to pelvic and/or para-aortic lymph nodes. Stage IIIC1 Positive pelvic nodes. Stage IIIC2 Positive para-aortic nodes with or without positive pelvic lymph nodes. Stage IV Tumor invades bladder and/or bowel mucosa, and/or distant metastases. Stage IVA Tumor invasion of bladder and/or bowel mucosa. Stage IVB Distant metastasis, including intra-abdominal metastases and/or inguinal nodes).Endocervical glandular involvement only should be considered as Stage I and no longer as Stage II.

Instructions:
1. Analyze all provided clinical and pathological findings.
2. Apply the FIGO 2018 staging criteria strictly using only the explicitly stated findings.
3. Explain how the documented findings support the assigned stage.
4. Use concise clinical reasoning language.
5. Clarify any unclear or missing findings that are relevant to FIGO 2018 stage.
6. Do not restate the full feature list.
7. Do not add commentary outside the requested structure.
8. All stages apply irrespective of tumor grade.
9. Ignore the extracted 'Extracted Histological Stage' if there's a conflict.

Output Format:

**2018 FIGO Stage rationale:**
- concise rationale explaining why the reported findings correspond to the assigned stage

<|end|>
<|start|>user<|message|>The key features and old 2018 FIGO stage from the pathology report are:

{key_features}
<|end|>
<|start|>assistant<|message|>Let's """

    STAGING="""<|start|>system<|message|>You are a clinical reasoning model specialized in gynecologic oncology.
Knowledge cutoff: 2026-2023
Current date: {cur_date}
Reasoning: medium
Valid channels: analysis, final. Channel must be included for every message.<|end|>

<|start|>developer<|message|>Given key uterine cancer features from a pathology report with an outdated FIGO 2018 stage, determine the FIGO 2023 Uterine Cancer Stage.
Respond strictly in the given Markdown structure. Do not restate the features or add commentary.

Following are FIGO 2023 staging for endometrial carcinoma. Stage I Confined to the uterine corpus and ovary. Stage IA Disease limited to the endometrium OR non-aggressive histological type, i.e. low-grade endometroid, with invasion of less than half of myometrium with no or focal lymphovascular space involvement (LVSI) OR good prognosis disease. Stage IA1 Non-aggressive histological type limited to an endometrial polyp OR confined to the endometrium. Stage IA2 Non-aggressive histological types involving less than half of the myometrium with no or focal LVSI. Stage IA3 Low-grade endometrioid carcinomas limited to the uterus and ovary. Stage IB Non-aggressive histological types with invasion of half or more of the myometrium, and with no or focal LVSI. Stage IC Aggressive histological types limited to a polyp or confined to the endometrium. Stage II Invasion of cervical stroma without extrauterine  =extension OR with substantial LVSI OR aggressive histological types with myometrial invasion. Stage IIA Invasion of the cervical stroma of non-aggressive histological types. Stage IIB Substantial LVSI of non-aggressive histological types. Stage IIC Aggressive histological types with any myometrial involvement. Stage III Local and/or regional spread of the tumor of any histological subtype. Stage IIIA Invasion of uterine serosa, adnexa, or both by direct extension or metastasis. Stage IIIA1 Spread to ovary or fallopian tube (except when meeting stage IA3 criteria). Stage IIIA2 Involvement of uterine subserosa or spread through the uterine serosa. Stage IIIB Metastasis or direct spread to the vagina and/or to the parametria or pelvic peritoneum. Stage IIIB1 Metastasis or direct spread to the vagina and/or the parametria. Stage IIIB2 Metastasis to the pelvic peritoneum. Stage IIIC Metastasis to the pelvic or para-aortic lymph nodes or both. Stage IIIC1 Metastasis to the pelvic lymph nodes. Stage IIIC2 Metastasis to para-aortic lymph nodes up to the renal vessels, with or without metastasis to the pelvic lymph nodes. Stage IV Spread to the bladder mucosa and/or intestinal mucosa and/or distance metastasis. Stage IVA Invasion of the bladder mucosa and/or the intestinal/bowel mucosa. Stage IVB Abdominal peritoneal metastasis beyond the pelvis. Stage IVC Distant metastasis, including metastasis to any extra- or intra-abdominal lymph nodes above the renal vessels, lungs, liver, brain, or bone
FIGO endometrial cancer stage with molecular classification. Stage designation Molecular findings in patients with early endometrial cancer (Stages I and II after surgical staging) Stage IAm_POLEmut: POLEmut endometrial carcinoma, confined to the uterine corpus or with cervical extension, regardless of the degree of LVSI or histological type. Stage IICm_p53abn: p53abn endometrial carcinoma confined to the uterine corpus with any myometrial invasion, with orwithout cervical invasion, and regardless of the degree of LVSI or histological type.
FIGO Stages I and II are based on surgical/anatomical and histological findings. In case the molecular classification reveals POLEmut or p53abn status, the FIGO stage is modified in the early stage of the disease. This is depicted in the FIGO stage by the addition of "m" for molecular classification, and a subscript is added to denote POLEmut or p53abn status, as shown below. MMRd or NSMP status do not modify early FIGO stages; however, these molecular classifications should be recorded for the purpose of data collection. When molecular classification reveals MMRd or NSMP, it should be recorded as Stage Im_MMRd or Stage Im_NSMP and Stage IIm_MMRd or Stage IIm_NSMP.
FIGO Stages III and IV are based on surgical/anatomical findings. The stage category is not modified by molecular classification; however, the molecular classification should be recorded if known. When the molecular classification is known, it should be recorded as Stage IIIm or Stage IVm with the appropriate subscript for the purpose of data collection. For example, when molecular classification reveals p53abn, it should be recorded as Stage IIIm_p53abn or Stage IVm_p53abn.

Instructions:
1. Analyze all provided pathological and clinical findings.
2. Use the provided FIGO 2018 stage only as the primary anatomical staging reference,.
3. Treat the provided FIGO 2018 stage as a high-confidence pathological summary when explicitly reported.
4. Use detailed clinical/pathological findings to refine or validate the reported stage.
5. If individual measurements or findings conflict with the explicitly reported pathological stage, prioritize the reported pathological stage unless there is strong direct evidence that the reported stage is impossible under FIGO 2023 criteria.
6. Re-stage the case strictly according to FIGO 2023 uterine cancer staging guidelines.
7. Incorporate all explicitly stated pathological findings.
8. Apply FIGO 2023 molecular classification rules only when molecular findings are explicitly provided.
9. Do not infer or assume:
   - Molecular subtype
   - Extent of LVSI
   - Any detail unless explicitly specified
11. Use the exact FIGO 2023 notation where applicable, including **substages** and molecular suffixes/subtypes explicitly.
13. Return only one final FIGO 2023 stage designation.

Output Format

**Anatomic Stage (FIGO 2023):**

**Molecular-Integrated Stage (FIGO 2023):**

**FIGO 2023 Stage:** 

**Rationale:**

---

<|end|>
<|start|>user<|message|>The key features of the patholgy report are:
---

{key_features}

---
<|end|>
<|start|>assistant<|channel|>analysis<|message|>"""

    DISCLAIMER = "⚠️ This tool is for educational purposes only. All staging decisions must be confirmed by a qualified gynecologic oncologist using the full FIGO 2023 guidelines"

    def word_count(text):
        return len(text.split())


    def format_extraction(report, max_words=1100):
        # print(word_count(report))

        if word_count(report) <= max_words:
            return [KEY_INFO.format(report=report)]

        lines = report.splitlines()

        parts = []
        current_part = []
        current_wc = 0

        for line in lines:
            lwc = word_count(line)

            # if adding this line exceeds limit → finalize current chunk
            if current_wc + lwc > max_words and current_part:
                parts.append("\n".join(current_part))
                current_part = [line]
                current_wc = lwc
            else:
                current_part.append(line)
                current_wc += lwc

        # add final chunk
        if current_part:
            parts.append("\n".join(current_part))

        formatted_reports = []
        # print(len(parts))
        for i, part in enumerate(parts):
            if i == 0 and data_args.report:
                formatted_reports.append(KEY_INFO.format(report=part))
            elif data_args.report:
                formatted_reports.append(RELAY_KEY_INFO_NEW.format(report=part))
            else:
                formatted_reports.append(GATHER_EVIDENCE.format(report=part))
        return formatted_reports

    def load_keyinfo(key_info):
        report = ""
        key_info = re.sub(r"\n```File Name: TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}```\n\n?", '', key_info, flags=re.MULTILINE)

        if data_args.evidence:
            return key_info
        elif data_args.process_findings:
            report= IMP_FINDINGS.format(cur_date = time.strftime('%Y-%m-%d'), key_features = key_info)
        elif data_args.old_stage:
            report = OLD_STAGE.format(cur_date = time.strftime('%Y-%m-%d'), key_features = key_info)
        else:
            report= STAGING.format(cur_date = time.strftime('%Y-%m-%d'), key_features = key_info)
        return report

    if knn_args.retomaton or knn_args.cluster_dstore:
        knn_wrapper = RetomatonWrapper(dstore_size=knn_args.dstore_size, dstore_dir=knn_args.dstore_dir, 
            dimension=dimension, 
            knn_sim_func=knn_args.knn_sim_func, knn_keytype=knn_args.knn_keytype,
            no_load_keys=knn_args.no_load_keys, move_dstore_to_mem=knn_args.move_dstore_to_mem, knn_gpu=knn_args.knn_gpu,
            recompute_dists=knn_args.recompute_dists,
            k=knn_args.k, lmbda=knn_args.lmbda, knn_temp=knn_args.knn_temp, probe=knn_args.probe,
            no_pointer=knn_args.no_pointer, min_knns=knn_args.min_knns, max_knns=knn_args.max_knns,
            members=knn_args.members)
    elif knn_args.knn:
        knn_wrapper = KNNWrapper(dstore_size=knn_args.dstore_size, dstore_dir=knn_args.dstore_dir, 
            dimension= dimension, 
            knn_sim_func=knn_args.knn_sim_func, knn_keytype=knn_args.knn_keytype,
            no_load_keys=knn_args.no_load_keys, move_dstore_to_mem=knn_args.move_dstore_to_mem, knn_gpu=knn_args.knn_gpu,
            recompute_dists=knn_args.recompute_dists,
            k=knn_args.k, lmbda=knn_args.lmbda, knn_temp=knn_args.knn_temp, probe=knn_args.probe)
    elif knn_args.save_knnlm_dstore or knn_args.build_index:
        knn_wrapper = KNNSaver(dstore_size=knn_args.dstore_size, dstore_dir=knn_args.dstore_dir, 
            dimension=dimension, knn_keytype=knn_args.knn_keytype)
    
    if knn_wrapper is not None:
        knn_wrapper.break_into(model)
        if knn_args.retomaton:
            if model_args.do_gen:
                knn_wrapper.do_gen = True
            knn_wrapper.load_retomaton()

    
    def parse_stage_old(actual, predicted):
        if not predicted:
            return 0

        match = re.match(r'^(I{1,3}|IV)([A-Z]+)([0-9]*)', predicted)
        if match:
            main = match.group(1)   # I, II, III, IV
            subtype = match.group(2)  # A, B, C
            number = match.group(3)   # 1, 2, 3,
        else:
            return 0
        match2 = re.match(r'^(I{1,3}|IV)([A-Z]+)([0-9]*)', actual)
        if match2:
            main2 = match2.group(1)   # I, II, III, IV
            subtype2 = match2.group(2)  # A, B, C
            number2 = match2.group(3)   # 1, 2,
        if main and main2:
            if main == main2:
                if subtype == subtype2:
                    return 0.66
                else:
                    return 0.33
        return 0
    
    
    pattern = r'^(IV|I{1,3})([A-Z]+?)([0-9A-Za-z]*?)$'

    def parse_stage(value):
        match = re.match(pattern, value)
        if not match:
            return None
        
        stage = match.group(1) or None
        letter = match.group(2) or None
        extra = match.group(3) or None
        # molecular = match.group(4) or None

        if extra == "":
            extra = None
        

        return {
            "stage": stage,
            "letter": letter,
            "extra": extra,
            # "molecular": molecular,
        }


    def stage_score(actual, predicted):
        pred = parse_stage(predicted)
        gold = parse_stage(actual)

        if not pred or not gold:
            return 0

        # Stage must match first
        if pred["stage"] != gold["stage"]:
            return 0

        # Full exact match
        if pred == gold:
            return 1.0

        # Collect comparable non-stage components from actual
        actual_components = []
        matched_components = 0

        for key in ["stage","letter", "extra"]:
            if gold[key] is not None:
                actual_components.append(key)
                if pred[key] == gold[key]:
                    matched_components += 1

        # If actual only has main stage
        if not actual_components:
            return 1.0

        # Partial score: stage matched, now score remaining actual components
        return (matched_components) / (len(actual_components))
    
    def check_result(content, actual_stage, correction_stage = 'UND'):
        if len(content.split())>500:
            return None
        content = content.replace('*', '')
        content = content.replace('<sub>','')
        content = content.replace("</sub>","")
        content = content.replace("_", '')
        content = content.replace('\\n','\n')
        content = content.replace("\u2011","-")
        content = content.replace('\u202f', ' ')
        content = content.replace('MolecularModifier','Molecular-Integrated')
        stages = re.findall(
            r"(?:Anatomic Stage \(FIGO 2023\)|Molecular-Integrated Stage \(FIGO 2023\)|FIGO 2023 Stage)\s*:\s*Stage\s+([A-Za-z0-9_]+)",
            content
        )
        if len(stages)==0:
            pattern = re.compile(
                r"(?:Anatomic Stage \(FIGO 2023\)|Molecular-Integrated Stage \(FIGO 2023\)|FIGO 2023 Stage)\s*:\s*\**\s*([^\n\r]+?)\s*(?=\n\s*\n|$)",
                re.IGNORECASE
            )

            stages = [
                re.sub(r"\s+", "", m.strip())
                for m in pattern.findall(content)
            ]
        if len(stages)==0:
            pattern = re.compile(
                r"(?:Anatomic Stage \(FIGO 2023\)|Molecular[--–—]Integrated Stage \(FIGO 2023\)|FIGO 2023 Stage)"
                r"\s*:\s*"
                r"([^\n\r]+)",
                re.IGNORECASE
            )
            stages = [
                re.sub(r"\s+", "", m.strip())
                for m in pattern.findall(content)
            ]
        mapping = {'1':'I', '2' : 'II', '3' : 'III', '4' : 'IV'}
        actual_stage = mapping.get(actual_stage[0], actual_stage[0]) + actual_stage[1:]
        match = next(
            (stage for stage in stages[:3] if actual_stage == stage),
            None
        )
        if not match:
            stages1 = [
                stage.strip()[:-1] if stage.endswith(("1", "2", "3")) else stage
                for stage in stages[:3]
            ]
            print(stages1)
            if actual_stage.endswith(("1", "2", "3")):
                actual_stage1 = actual_stage[:-1]
            else:
                actual_stage1 = actual_stage
            match = next(
                (stage for stage in stages1[:3] if actual_stage1 == stage),
                None
            )
        if match:
            print(stages[:3], actual_stage, match, 1)

            return {'Prediction':stages[:3], 'Actual stage': actual_stage, 'Predicted stage': match, 'Accuracy': 1}
        else:
            if correction_stage != 'UND' and stages[0]==correction_stage:
                print(stages[:3], correction_stage,stages[0], 1)
                return {'Prediction':stages[:3], 'Actual stage': actual_stage, 'Predicted stage': stages[0], 'Accuracy': 1, 'Correction': correction_stage, 'Coorected Accuracy': 1}            
            elif stages:
                return {'Prediction':stages[:3], 'Actual stage': actual_stage, 'Predicted stage': re.sub(r"[^A-Za-z0-9\s]", "", stages[0]), 'Accuracy': 0}
            else:
                return {'Prediction':stages[:3], 'Actual stage': actual_stage, 'Predicted stage': 'UND', 'Accuracy': 0}

    def write_result(root, output, filename, idx=0, actual_stage=None):
        mode = 'w'
        if knn_args.retomaton:
            dir = root + f"/reto{knn_args.dstore_size}_{knn_args.lmbda}"
            root = dir
        else:
            dir = root + "/misc"
            root = root + '/main'
        if not os.path.exists(dir):
            os.makedirs(dir)
        if not os.path.exists(root):
            os.makedirs(root)
        logger.info(f'Writing to {root}')
        if data_args.report:
            if idx == 0:
                with open(root + f"/{file_name}_key_info.md", mode) as file:
                    file.write(f"\n\n```File Name: {filename}```\n\n")
                    if 'assistantfinal' in output:
                        file.write(output.split('assistantfinal')[-1])
                    elif 'final' in output:
                        file.write(output.split('final')[-1])
            else:
                with open(root + f"/{file_name}_key_info{idx}.md", mode) as file:
                    file.write(f"\n\n```File Name: {filename}```\n\n")
                    file.write(output.split('assistantfinal')[-1])
            with open(dir + f"/{filename}_findings_cot.txt", 'w') as file:
                file.write(output.split('assistantfinal')[0].split('<|channel|>analysis')[-1])
        if data_args.evidence:
            if idx == 0:
                with open(root + f"/{file_name}_evidence.md", mode) as file:
                    file.write(f"\n\n```File Name: {filename}```\n\n")
                    if 'assistantfinal' in output:
                        file.write(output.split('assistantfinal')[-1])
                    elif 'final###' in output:
                        file.write(output.split('final')[-1])
            else:
                with open(root + f"/{file_name}_evidence{idx}.md", mode) as file:
                    file.write(f"\n\n```File Name: {filename}```\n\n")
                    if 'assistantfinal' in output:
                        file.write(output.split('assistantfinal')[-1])
                    elif 'final###' in output:
                        file.write(output.split('final')[-1])
            with open(dir + f"/{filename}_evidence_cot.txt", 'w') as file:
                file.write(output.split('assistantfinal')[0].split('<|channel|>analysis')[-1])
        if data_args.process_findings:
            with open(root + f"/{file_name}_processed_info.md", mode) as file:
                file.write(f"\n\n```File Name: {filename}```\n\n")
                file.write(output.split('assistantfinal')[-1])
            with open(dir + f"/{filename}_findings_processed_cot.txt", 'w') as file:
                file.write(output.split('assistantfinal')[0].split('<|channel|>analysis')[-1])
        if data_args.old_stage:
            with open(root + f"/{file_name}_old_stage_info.md", mode) as file:
                # file.write(f"\n\n```File Name: {filename}```\n\n")
                file.write(output.split('assistantfinal')[-1])
            with open(dir + f"/{filename}_old_stage_cot.txt", 'w') as file:
                file.write(output.split('assistantfinal')[0].split('<|channel|>analysis')[-1])
        if data_args.restage:
            with open(root + f"/{file_name}_restage.md", mode) as file:
                file.write(f"\n\n```File Name: {filename}```\n\n")
                file.write(output.split('assistantfinal')[-1])
            with open(dir + f"/{filename}_restage_cot.txt", 'a') as file:
                file.write(output.split('assistantfinal')[0].split('<|start|>assistant<|message|>')[-1])
            to_path = f"bibm_reto_test.csv" if knn_args.retomaton else f"bibm_icl_test.csv"
            print(f"logging results to {to_path}")
            if os.path.exists(to_path):
                mode = 'a'
            check = check_result(output, actual_stage)
            if check is None:
                return
            to_csv = {'File': filename} | check
            with open(to_path, mode=mode, newline='', encoding='utf-8') as csv_file:
                
                writer = csv.DictWriter(csv_file, fieldnames=to_csv.keys())
                mapping = {'1':'I', '2' : 'II', '3' : 'III', '4' : 'IV'}
                actual_stage = mapping.get(actual_stage[0], actual_stage[0]) + actual_stage[1:]
                if mode == 'w':
                    writer.writeheader()
                writer.writerow(to_csv)

    def update_molecular_section_old(text_block, molec):

        # 0=null, 1=p53, 2=MMRd, 3=NSMP, 4=POLE
        updates = {}
        if '0' in molec:
            return text_block
        if '1' in molec:
            updates["Copy number high/p53 abnormal"] = "Positive"
        if '2' in molec:
            updates["Mismatch repair deficient"]= "Positive",
        if '3' in molec:
            updates["Copy number low/no specific molecular profile"]= 'Positve'
        if '4' in molec:
            updates["DNA polymerase epsilon (POLE) mutated"]= 'Positive',

        lines = text_block.split("\n")
        new_lines = []

        for line in lines:
            updated = False

            for key, val in updates.items():
                if key in line:
                    if pd.notna(val) and str(val).lower() not in ["none", "not reported", "no", "0"]:
                        # Replace "Not reported" OR append
                        if "not reported" in line.lower() or 'none' in line.lower() or 'no' in line.lower():
                            line = f"- {key}: {val}"
                        else:
                            line = f"{line}; {val}"
                    # else → keep as is (Not reported)
                    updated = True
                    break

            new_lines.append(line)

        return "\n".join(new_lines)
        
    def update_molecular_section(text_block, molec):

        # 0=null, 1=p53, 2=MMRd, 3=NSMP, 4=POLE
        updates = {}
        if '0' in molec:
            return text_block
        if '1' in molec:
            updates["Copy number high/p53 abnormal"] = "Positive"
        if '2' in molec:
            updates["Mismatch repair deficient"]= "Positive"
        if '3' in molec:
            updates["Copy number low/no specific molecular profile"]= 'Positive'
        if '4' in molec:
            updates["DNA polymerase epsilon (POLE) mutated"]= 'Positive'
        molec_text = """**Molecular Classification:**"""

        for key,value in updates.items():
            molec_text+= f"""
- {key}: {value}"""

        if '**FIGO Stage(2018)**' not in text_block:
            text_block +=molec_text
        else:
            text = text_block.split('**FIGO Stage(2018)**')
            text_block = f"""{text[0]}{molec_text}

**FIGO Stage(2018)**{text[-1]}"""
        return text_block
    
    def update_old_stage(text_block, stage_2018):
        if stage_2018 != 'UND':
            mapping = {'1':'I', '2' : 'II', '3' : 'III', '4' : 'IV'}
            stage_2018 = mapping.get(stage_2018[0], stage_2018[0]) + stage_2018[1:]
        text_block+=f"""

**FIGO Stage(2018)**: {stage_2018}
"""
        return text_block

    def find_files(root_directory, ext):
        file_list = []

        # Validate root directory exists
        if not os.path.exists(root_directory):
            return file_list

        print(f"Scanning directory: {root_directory}")

        # os.walk recursively yields (dirpath, dirnames, filenames) for each directory
        # This is more efficient than recursive function calls for deep hierarchies
        for dirpath, dirnames, filenames in os.walk(root_directory):
            for filename in filenames:
                # Case-insensitive TXT detection to handle .TXT, .txt, .Txt, etc.
                if filename.lower().endswith(ext):
                    if ('claude' in dirpath or 'reto' in dirpath or 'new' in dirpath or 'lm' in dirpath) and ext == ".txt":
                        continue
                    txt_path = os.path.join(dirpath, filename)
                    file_list.append(txt_path)

        print(f"Found {len(file_list)} text file(s) to process")
        return file_list

    time = datetime.datetime.now()
    
    if model_args.do_gen is not None:
        batch_size = 2
        num_beams = 5
        tokenizer.padding_side='left'
        
        text_generator = pipeline("text-generation", model=model, tokenizer=tokenizer)
        if data_args.report:
            ext = ".txt"
        elif data_args.evidence:
            ext = "key_info.md"
            ext_1 = ".txt"
        elif data_args.process_findings:
            ext = "key_info.md"
        elif data_args.old_stage:
            ext = "processed_info.md"
        elif data_args.restage:
            ext = "old_stage_info.md"

        if data_args.train_file:
            file_df = pd.read_csv(data_args.train_file, header='infer')
            # file_df = file_df.head(2)
            num_files = file_df.shape[0]
        if not data_args.report:
            f = find_files(data_args.input_dir, ext)
        
        for idx, row in file_df.iterrows():
            try:
                file_path = row['path'] 
                file_name = row['Numerical identifer']
                stage = row['2023 FIGO stage postop']
                # if stage not in ['1B', '2B']:
                #     continue
                file_dir = '/data/rushitha/cancer/qwen-ocr/' + file_path
                if data_args.report:
                    path = data_args.op_dir + '/main' if data_args.op_dir else file_dir
                    output_file = os.path.join(
                        path,
                        f"{file_name}_key_info.md"
                    )
                    # print(output_file)
                elif data_args.evidence:
                    path = data_args.op_dir + '/evidence' if data_args.op_dir else file_dir
                    output_file = os.path.join(
                        path,
                        f"{file_name}_evidence.md"
                    )
                elif data_args.process_findings:
                    path = data_args.op_dir + '/main' if data_args.op_dir else file_dir
                    output_file = os.path.join(
                        path,
                        f"{file_name}_processed_info.md"
                    )
                elif data_args.old_stage:
                    path = data_args.op_dir + '/evidence' if data_args.op_dir else file_dir
                    output_file = os.path.join(
                        path,
                        f"{file_name}_old_stage_info.md"
                    )
                elif data_args.restage:
                    prefix_path = data_args.op_dir + '/main' if data_args.op_dir else file_dir
                    if knn_args.retomaton:
                        prefix_path += '/reto'+str(knn_args.dstore_size)+'_'+str(knn_args.lmbda)+'/'
                    output_file = os.path.join(
                        prefix_path,
                        f"{file_name}_restage.md"
                    )
                if output_file:
                    if os.path.exists(output_file) and not data_args.retry:
                        logger.info(f"Skipping {output_file}, already processed")
                        continue
                if data_args.report:
                    f = find_files(file_dir, ext)
                    if len(f)!=0: file = f[0]
                    else: continue
                elif data_args.evidence:
                    f1 = find_files(file_dir, ext_1)
                    if len(f1)!=0: file1 = f1[0]
                    else: continue
                    file = data_args.input_dir + '/' + file_name + '_' + ext
                    if file not in f:
                        print(file, "not found")
                        continue
                else:
                    file = data_args.input_dir + '/' + file_name + '_' + ext
                    if file not in f:
                        print(file, "not found")
                        continue
                if not isinstance(file, str):
                    continue
                read_file = open(file, 'r').read()
                read_file = read_file.replace('&nbsp;','')
                file_path = data_args.op_dir if data_args.op_dir else os.path.dirname(file)
                
                start = datetime.datetime.now()
                print(f"Processing file: {file_name}")
                if data_args.report:
                    logger.info(f"Extracting key info from {idx+1}/{num_files}: {file}.")
                    max_new_tokens = 2048 + 1024
                    input = format_extraction(read_file)
                    output = text_generator(input[0], 
                        batch_size = batch_size, 
                        max_new_tokens=max_new_tokens,
                        num_beams = num_beams, 
                        temperature = 0.2,
                        top_p = 0.9,
                        repetition_penalty = 2.0,
                        early_stopping =  True,
                    )
                    if 'assistantfinal' not in output[0]['generated_text']:
                        if 'final' not in output[0]['generated_text']:
                            logger.error("Extraction incomplete")
                            final_key_info = output[0]['generated_text']
                            continue
                    id = 0 if len(input) == 1 else 1
                    write_result(file_path, output[0]['generated_text'], file_name, id) 
                    if len(input) > 1:
                        for i in range(1,len(input)):
                            key_info = output[0]['generated_text'].split('assistantfinal')[-1]
                            logger.info(f"Intermediary findings\n {key_info}")
                            key_info = key_info.replace("Key Findings from Pathology Report", "Key Findings from starting pages of Pathology Report")
                            curr_input = input[i] + key_info + '\n---\n<|end|>\n<|start|>assistant<|channel|>analysis<|message|>'
                            output = text_generator(curr_input, 
                                batch_size = batch_size, 
                                max_new_tokens=max_new_tokens + 1024, 
                                num_beams = num_beams, 
                                temperature = 0.2,
                                top_p = 0.9,
                                repetition_penalty = 2.0,
                                early_stopping =  True,
                            )
                            if 'assistantfinal' not in output[0]['generated_text']:
                                logger.error(f"{output[0]['generated_text']}\nExtraction incomplete")
                                continue
                            if i < len(input)-1: write_result(file_path, output[0]['generated_text'], file_name, i+1) 
                    final_key_info = output[0]['generated_text'].split('assistantfinal')[-1]
                    final_key_info = final_key_info.replace("Key Findings from starting pages of Pathology Report", "Key Findings from Pathology Report")
                    write_result(file_path, output[0]['generated_text'], file_name, 0)
                    if data_args.process_findings:
                        process_input = IMP_FINDINGS.format(cur_date = time.strftime('%Y-%m-%d'), key_features = final_key_info) 
                if data_args.evidence:          
                    logger.info(f"Extracting evidence from {idx+1}/{num_files}: {file}.")
                    max_new_tokens = 2048 + 1024
                    report = open(file1, 'r').read()
                    input = format_extraction(report) 
                    key_info = load_keyinfo(read_file)
                    output = text_generator(input[0]+f"Key clinical findings: \n---\n{key_info}\n---\n<|end|>\n<|start|>assistant<|channel|>analysis<|message|>", 
                        batch_size = batch_size, 
                        max_new_tokens=max_new_tokens,
                        num_beams = num_beams, 
                        temperature = 0.2,
                        top_p = 0.9,
                        repetition_penalty = 2.0,
                        early_stopping =  True,
                    )
                    if 'assistantfinal' not in output[0]['generated_text']:
                        if 'final' not in output[0]['generated_text']:
                            logger.error("Extraction incomplete")
                            final_key_info = output[0]['generated_text']
                            continue
                    id = 0 if len(input) == 1 else 1
                    write_result(file_path, output[0]['generated_text'], file_name, id) 
                    if len(input) > 1:
                        for i in range(1,len(input)):
                            key_info = output[0]['generated_text'].split('assistantfinal')[-1]
                            if 'assistantfinal' in output[0]['generated_text']:
                                key_info = output[0]['generated_text'].split('assistantfinal')[-1]
                            elif 'final###' in output[0]['generated_text']:
                                key_info = output[0]['generated_text'].split('final')[-1]
                            logger.info(f"Intermediary findings\n {key_info}")
                            curr_input = input[i] + f"Key clinical findings: \n---\n{key_info}\n---\n<|end|>\n<|start|>assistant<|channel|>analysis<|message|>"
                            output = text_generator(curr_input, 
                                batch_size = batch_size, 
                                max_new_tokens=max_new_tokens + 1024, 
                                num_beams = num_beams, 
                                temperature = 0.2,
                                top_p = 0.9,
                                repetition_penalty = 2.0,
                                early_stopping =  True,
                            )
                            if 'assistantfinal' not in output[0]['generated_text']:
                                logger.error(f"{output[0]['generated_text']}\nExtraction incomplete")
                                continue
                            if i < len(input)-1: write_result(file_path, output[0]['generated_text'], file_name, i+1) 
                    final_key_info = output[0]['generated_text'].split('assistantfinal')[-1]
                    final_key_info = final_key_info.replace("Key Findings from starting pages of Pathology Report", "Key Findings from Pathology Report")
                    write_result(file_path, output[0]['generated_text'], file_name, 0)
                if data_args.process_findings:# or data_args.report:
                    logger.info(f"Processing key info: {idx+1}/{num_files}: {file}.")
                    max_new_tokens = 2048 + 1048
                    key_info = load_keyinfo(read_file)
                    print(f"key info: {len(key_info.split())}")
                    if len(key_info.split()) > 850:
                        continue
                    output = text_generator(key_info, 
                        batch_size = batch_size, 
                        max_new_tokens=max_new_tokens, 
                        num_beams = num_beams, 
                        temperature = 0.1,
                        top_p = 0.9,
                        repetition_penalty = 2.0,
                        early_stopping =  True,
                    )
                    if 'assistantfinal' not in output[0]['generated_text']:
                        logger.error(f"Processing findings incomplete\n{output[0]['generated_text']}")
                        continue
                    key_findings = output[0]['generated_text']
                    logger.info(f"Key findings processed\n {key_findings.split('assistantfinal')[-1]}")
                    
                    write_result(file_path, key_findings, file_name)
                if data_args.old_stage:
                    logger.info(f"Adding previous diagnosis info: {idx+1}/{num_files}: {file}.")
                    max_new_tokens = 2048
                    read_file = read_file.replace('Histological Stage', 'Extracted Histological Stage')                   
                    if row['Molecular analysis of tumor performed? (1=yes, 0=no)'] != '0' and row['Molecular analysis of tumor performed? (1=yes, 0=no)'] != 'UND' and row['Molecular categorization (0=null, 1=p53, 2=MMRd, 3=NSMP, 4=POLE)']!= 'UND' :
                        read_file = update_molecular_section(read_file, row['Molecular categorization (0=null, 1=p53, 2=MMRd, 3=NSMP, 4=POLE)'])
                    if row['2018 FIGO stage postop'] == 'UND':
                        write_result(file_path, read_file, file_name)
                        continue
                    read_file = update_old_stage(read_file, row['2018 FIGO stage postop'])
                    key_info = load_keyinfo(read_file)
                    if len(key_info.split()) > 850:
                        continue
                    output = text_generator(key_info, 
                        batch_size = batch_size, 
                        max_new_tokens=max_new_tokens, 
                        num_beams = num_beams, 
                        temperature = 0.3,
                        top_p = 0.9,
                        repetition_penalty = 2.0,
                        early_stopping =  True,
                    )
                    if 'assistantfinal' not in output[0]['generated_text']:
                        logger.info(output[0]['generated_text'])
                        logger.error(f"Processing findings incomplete")
                        continue
                    rationale = output[0]['generated_text'].split('assistantfinal')[-1]
                    read_file+=rationale
                    write_result(file_path, read_file, file_name)
                    
                if data_args.restage:# or data_args.report:
                    logger.info(f"Restaging from key info {idx+1}/{num_files}: {file}.")
                    max_new_tokens = 4196
                    key_info = load_keyinfo(read_file)
                    # logger.info(key_info)
                    output = text_generator(key_info, 
                        batch_size = batch_size, 
                        max_new_tokens=max_new_tokens,
                        num_beams = num_beams, 
                        temperature = 0.3,
                        top_p = 0.9,
                        repetition_penalty = 2.0,
                        early_stopping =  True,
                    )
                    if 'assistantfinal' not in output[0]['generated_text']:
                        logger.error(f"Extraction incomplete")
                        continue
                    restaged = output[0]['generated_text']
                    logger.info(f"Restaged\n {restaged.split('assistantfinal')[-1]}")
                    actual_stage = file_df[file_df['Numerical identifer'] == file_name]['2023 FIGO stage postop'].values[0]
                    print(f"actual stage: {actual_stage}")
                    write_result(file_path, restaged, file_name, None, actual_stage)
                if data_args.recommend:
                    logger.info(f"Generating treatment recommendation for the pathology report. Name: {raw_datasets[data_args.eval_subset][idx]['Numerical identifer']}.")
                    output = text_generator(recommendation_input, batch_size = batch_size, max_new_tokens=2048, num_beams = num_beams)
                    if 'assistantfinal' not in output[0]['generated_text']:
                        logger.error(f"Restaging incomplete")
                        continue
                    treatment = output[0]['generated_text'].split('assistantfinal')[-1]
                    logger.info(f"Treatment\n {treatment}")
                    path = f"{data_args.op_dir}/{raw_datasets[data_args.eval_subset][idx]['Numerical identifer']}/treatment_{time.strftime('%Y-%m-%d_%H:%M')}"
                    write_result(path, treatment, raw_datasets[data_args.eval_subset][idx])
            except Exception as e:
                # raise e
                logger.error(f"{e}")
                continue
            logger.info(f"That took {datetime.datetime.now()-start}s")
            
    if knn_args.build_index:
        knn_wrapper.build_index()

    if knn_args.cluster_dstore:
        knn_wrapper.cluster_dstore(num_clusters=knn_args.num_clusters, sample_size=knn_args.sample_size, model=model)
    
    if knn_wrapper is not None:
        knn_wrapper.break_out()


if __name__ == "__main__":
    main()

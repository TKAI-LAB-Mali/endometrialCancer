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
#
# Modified and extended by the Trustworthy Knowledge-Driven Artificial
# Intelligence (TKAI) Lab for EndoRetoMaton. See THIRD_PARTY_NOTICES.md
# for provenance and retained license notices.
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
import requests
    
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
from retomaton_gpu import RetomatonWrapper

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
    confined: bool = field(
        default=False, metadata={"help": "prompt selection"}
    )
    metastasis: bool = field(
        default=False, metadata={"help": "prompt selection stage 3,4"}
    )
    base: bool = field(
        default=False, metadata={"help": "Input type key information -> base prompt -> FIGO 2023 stage"}
    )
    report: bool = field(
        default=False, metadata={"help": "Input type Pathology report, task extract key info"}
    )
    process_findings: bool = field(
        default=False, metadata={"help": "Input type key information -> Processed info"}
    )
    extent: bool = field(
        default=False, metadata={"help": "Input type key information -> broader staging classification"}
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
    no_load_keys: bool = field(default=False)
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
        # "use_auth_token": True if model_args.use_auth_token else None,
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
        # "use_auth_token": True if model_args.use_auth_token else None,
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
            # use_auth_token=True if model_args.use_auth_token else None,
        )
        # cfg = GptOssConfig.from_pretrained(model)
        # print(f"cfg: {cfg.quantization_config}")
    else:
        model = GptOssForCausalLM.from_config(config)
        n_params = sum(dict((p.data_ptr(), p.numel()) for p in model.parameters()).values())
        logger.info(f"Training new model from scratch - Total size={n_params/2**20:.2f}M params")

    model.resize_token_embeddings(len(tokenizer))
    logger.info(f'Model assigned to {model.device}')
    # logger.info(model.hf_device_map)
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

    IMP_FINDINGS = '''<|start|>system<|message|>You are a gynecologic oncology data assistant. Given extracted findings from an endometrial cancer report, your task is derive myometrial invasion percentage, LVSI extent, pelvic and extra-pelvic peritoneal metastasis if not already stated.
Knowledge cutoff: 2026-2023
Current date: {cur_date}
Reasoning: medium
Valid channels: analysis, final. Channel must be included for every message.<|end|>

<|start|>developer<|message|>Given key clinical findings from a uterine cancer pathology report, retain the important details and derive based on the instructions:

1. Maintain the same headings and indentation style.
2. Do not add additional headings.
3. Fields that are "Not reported" can be ommitted.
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
15. Metastatic deposits, implants, or nodules on the 'peritoneal surface' of pelvic organs (e.g., sigmoid serosa, bladder serosa, rectal serosa, cul-de-sac, pelvic sidewall) should be recorded as Pelvic Peritoneal Metastasis.
16. Based on the organs involved indicate the pelvic and extra-pelvic peritoneal meastases in detail.
17. Do not ommit 'Other important information' unless it's already stated in the named fields.

<|end|>

<|start|>user<|message|>
Key clinical findings:
{key_features}
<|end|>
<|start|>assistant<|channel|>analysis<|message|>
'''

    EXTENT = """<|start|>system<|message|>You are a clinical reasoning model specialized in gynecological oncology.
Knowledge cutoff: 2026-2023
Current date: {cur_date}
Reasoning: low
Valid channels: analysis, final. Channel must be included for every message.<|end|>

<|start|>developer<|message|>Given key uterine cancer features from a pathology report, determine the extent of the disease.


Instructions:
0. Donot apply the 2018 staging guidelines and strictly use the instructions below.
1. If there is distant metastatic disease or invasion of the bladder or bowel mucosa → Stage IV.
 - Bladder mucosal invasion
 - Bowel/intestinal mucosal invasion
 - Extrapelvic peritoneal metastasis
 - Extra-abdominal lymph nodes
 - Distant organs (lung, liver, brain, bone, etc.)
2. Else, if there is local or regional spread beyond the uterus → Stage III.
 - Adnexal involvement
 - Uterine serosal involvement
 - Vaginal involvement
 - Parametrial involvement
 - Pelvic peritoneal involvement
 - Pelvic lymph nodes
 - Para-aortic lymph nodes
3. Else, the cancer is confined to the uterus (including the cervix) → Stage I or II.
 - Stage I: Confined to the uterine corpus.
 - Stage II: Cervical stromal invasion but no spread beyond the uterus.

Output Format:

Possible Stage: 

Rationale:

---

<|end|>
<|start|>user<|message|>The key features of the pathology report are:
---

{key_features}

---
<|end|>
<|start|>assistant<|message|>
"""
    BASE_STAGING="""<|start|>system<|message|>You are a clinical reasoning model specialized in gynecologic oncology.
Knowledge cutoff: 2026-2023
Current date: {cur_date}
Reasoning: medium
Valid channels: analysis, final. Channel must be included for every message.<|end|>

<|start|>developer<|message|>Given key uterine cancer features from a pathology report, determine the FIGO 2023 Uterine Cancer Stage.
Respond strictly in the given Markdown structure. Do not restate the features or add commentary.

Output Format

**Anatomic Stage (FIGO 2023):**

**Molecular-Integrated Stage (FIGO 2023):**

**FIGO 2023 Stage:** 

**Rationale:**

---

<|end|>
<|start|>user<|message|>The key features of the pathology report are:
---

{key_features}

---
<|end|>
<|start|>assistant<|message|>"""

    STAGING_CONFINED="""<|start|>system<|message|>You are a clinical reasoning model specialized in gynecologic oncology.
Knowledge cutoff: 2026-2023
Current date: {cur_date}
Reasoning: medium
Valid channels: analysis, final. Channel must be included for every message.<|end|>

<|start|>developer<|message|>Given key uterine cancer features from a pathology report, determine the FIGO 2023 Uterine Cancer Stage.
Respond strictly in the given Markdown structure. Do not restate the features or add commentary.

Following are FIGO 2023 staging for endometrial carcinoma. 
Stage I Confined to the uterine corpus and ovary. 
	Stage IA Disease limited to the endometrium OR non-aggressive histological type, i.e. low-grade endometroid, with invasion of less than half of myometrium with no or focal lymphovascular space involvement (LVSI) OR good prognosis disease. 
		Stage IA1 Non-aggressive histological type limited to an endometrial polyp OR confined to the endometrium. 
		Stage IA2 Non-aggressive histological types involving less than half of the myometrium with no or focal LVSI. 
		Stage IA3 Low-grade endometrioid carcinomas limited to the uterus and ovary. 
	Stage IB Non-aggressive histological types with invasion of half or more of the myometrium, and with no or focal LVSI. 
	Stage IC Aggressive histological types limited to a polyp or confined to the endometrium. 
Stage II Invasion of cervical stroma without extrauterine extension OR with substantial LVSI OR aggressive histological types with myometrial invasion. 	Stage IIA Invasion of the cervical stroma of non-aggressive histological types. 
	Stage IIB Substantial LVSI of non-aggressive histological types. 
	Stage IIC Aggressive histological types with any myometrial involvement. 
FIGO endometrial cancer stage with molecular classification. Stage designation Molecular findings in patients with early endometrial cancer (Stages I and II after surgical staging) 
Stage IAm_POLEmut: POLEmut endometrial carcinoma, confined to the uterine corpus or with cervical extension, regardless of the degree of LVSI or histological type. 
Stage IICm_p53abn: p53abn endometrial carcinoma confined to the uterine corpus with any or no myometrial invasion, with or without cervical invasion, and regardless of the degree of LVSI or histological type.
FIGO Stages I and II are based on surgical/anatomical and histological findings. In case the molecular classification reveals POLEmut or p53abn status, the FIGO stage is modified in the early stage of the disease. This is depicted in the FIGO stage by the addition of "m" for molecular classification, and a subscript is added to denote POLEmut or p53abn status, as shown below. MMRd or NSMP status do not modify early FIGO stages; however, these molecular classifications should be recorded for the purpose of data collection. When molecular classification reveals MMRd or NSMP, it should be recorded as Stage Im_MMRd or Stage Im_NSMP and Stage IIm_MMRd or Stage IIm_NSMP.

Instructions:
1. Analyze all provided pathological and clinical findings.
2. Re-stage the case strictly according to FIGO 2023 uterine cancer staging guidelines.
3. Incorporate all explicitly stated pathological findings.
4. Apply FIGO 2023 molecular classification rules only when molecular findings are explicitly provided.
5. Do not infer or assume:
   - Molecular subtype
   - Extent of LVSI
   - Any detail unless explicitly specified
6. Use the exact FIGO 2023 notation where applicable, including **substages** and molecular suffixes/subtypes explicitly.
7. If a case satisfies the criteria for multiple substages within the same overall stage, assign the most advanced applicable substage.
8. Return only one final FIGO 2023 stage designation.

Output Format

**Anatomic Stage (FIGO 2023):**

**Molecular-Integrated Stage (FIGO 2023):**

**FIGO 2023 Stage:** 

**Rationale:**

---

<|end|>
<|start|>user<|message|>The key features of the pathology report are:
---

{key_features}

---
<|end|>
<|start|>assistant<|channel|>analysis<|message|>"""

    STAGING="""<|start|>system<|message|>You are a clinical reasoning model specialized in gynecologic oncology.
Knowledge cutoff: 2026-2023
Current date: {cur_date}
Reasoning: medium
Valid channels: analysis, final. Channel must be included for every message.<|end|>

<|start|>developer<|message|>Given key uterine cancer features from a pathology report with an outdated FIGO 2018 stage, determine the FIGO 2023 Uterine Cancer Stage.
Respond strictly in the given Markdown structure. Do not restate the features or add commentary.

Following are FIGO 2023 staging for endometrial carcinoma. 
Stage I Confined to the uterine corpus and ovary. 
    Stage IA Disease limited to the endometrium OR non-aggressive histological type, i.e. low-grade endometroid, with invasion of less than half of myometrium with no or focal lymphovascular space involvement (LVSI) OR good prognosis disease. 
        Stage IA1 Non-aggressive histological type limited to an endometrial polyp OR confined to the endometrium. 
        Stage IA2 Non-aggressive histological types involving less than half of the myometrium with no or focal LVSI. 
        Stage IA3 Low-grade endometrioid carcinomas limited to the uterus and ovary. 
    Stage IB Non-aggressive histological types with invasion of half or more of the myometrium, and with no or focal LVSI. 
    Stage IC Aggressive histological types limited to a polyp or confined to the endometrium. 
Stage II Invasion of cervical stroma without extrauterine  =extension OR with substantial LVSI OR aggressive histological types with myometrial invasion. 	Stage IIA Invasion of the cervical stroma of non-aggressive histological types. 
    Stage IIB Substantial LVSI of non-aggressive histological types. 
    Stage IIC Aggressive histological types with any myometrial involvement. 
Stage III Local and/or regional spread of the tumor of any histological subtype. 
    Stage IIIA Invasion of uterine serosa, adnexa, or both by direct extension or metastasis. 
        Stage IIIA1 Spread to ovary or fallopian tube (except when meeting stage IA3 criteria). 
        Stage IIIA2 Involvement of uterine subserosa or spread through the uterine serosa. 
    Stage IIIB Metastasis or direct spread to the vagina and/or to the parametria or pelvic peritoneum. 
        Stage IIIB1 Metastasis or direct spread to the vagina and/or the parametria. 
        Stage IIIB2 Metastasis to the pelvic peritoneum. 
    Stage IIIC Metastasis to the pelvic or para-aortic lymph nodes or both. 
        Stage IIIC1 Metastasis to the pelvic lymph nodes. 
        Stage IIIC2 Metastasis to para-aortic lymph nodes up to the renal vessels, with or without metastasis to the pelvic lymph nodes. 
Stage IV Spread to the bladder mucosa and/or intestinal mucosa and/or distance metastasis. 
    Stage IVA Invasion of the bladder mucosa and/or the intestinal/bowel mucosa. 
    Stage IVB Abdominal peritoneal metastasis beyond the pelvis. 
    Stage IVC Distant metastasis, including metastasis to any extra- or intra-abdominal lymph nodes above the renal vessels, lungs, liver, brain, or bone
FIGO endometrial cancer stage with molecular classification. Stage designation Molecular findings in patients with early endometrial cancer (Stages I and II after surgical staging) 
Stage IAm_POLEmut: POLEmut endometrial carcinoma, confined to the uterine corpus or with cervical extension, regardless of the degree of LVSI or histological type. 
Stage IICm_p53abn: p53abn endometrial carcinoma confined to the uterine corpus with any or no myometrial invasion, with or without cervical invasion, and regardless of the degree of LVSI or histological type.
Good prognosis: pathogenic POLE mutation (POLEmut) 
Intermediate prognosis: mismatch repair deficiency (MMRd)/microsatellite instability and no specific molecular profile (NSMP)
Poor prognosis: p53 abnormal (p53abn)
FIGO Stages I and II are based on surgical/anatomical and histological findings. In case the molecular classification reveals POLEmut or p53abn status, the FIGO stage is modified in the early stage of the disease. This is depicted in the FIGO stage by the addition of "m" for molecular classification, and a subscript is added to denote POLEmut or p53abn status, as shown below. MMRd or NSMP status do not modify early FIGO stages; however, these molecular classifications should be recorded for the purpose of data collection. When molecular classification reveals MMRd or NSMP, it should be recorded as Stage Im_MMRd or Stage Im_NSMP and Stage IIm_MMRd or Stage IIm_NSMP.

Instructions:
1. Analyze all provided pathological and clinical findings.
2. Re-stage the case strictly according to FIGO 2023 uterine cancer staging guidelines.
3. Incorporate all explicitly stated pathological findings.
4. Apply FIGO 2023 molecular classification rules only when molecular findings are explicitly provided.
5. Do not infer or assume:
    - Molecular subtype
    - Extent of LVSI
    - Any detail unless explicitly specified
6. Use the exact FIGO 2023 notation where applicable, including **substages** and molecular suffixes/subtypes explicitly.
7. If a case satisfies the criteria for multiple substages within the same overall stage, assign the most advanced applicable substage.
8. Return only one final FIGO 2023 stage designation.

Output Format

**Anatomic Stage (FIGO 2023):**

**Molecular-Integrated Stage (FIGO 2023):**

**FIGO 2023 Stage:** 

**Rationale:**

---

<|end|>
<|start|>user<|message|>The key features of the pathology report are:
---

{key_features}

---
<|end|>
<|start|>assistant<|channel|>analysis<|message|>"""

    STAGING_METASTASIZED="""<|start|>system<|message|>You are a clinical reasoning model specialized in gynecologic oncology.
Knowledge cutoff: 2026-2023
Current date: {cur_date}
Reasoning: medium
Valid channels: analysis, final. Channel must be included for every message.<|end|>

<|start|>developer<|message|>Given key uterine cancer features from a pathology report, determine the FIGO 2023 Uterine Cancer Stage.
Respond strictly in the given Markdown structure. Do not restate the features or add commentary.

Following are FIGO 2023 staging for endometrial carcinoma. 
Stage III Local and/or regional spread of the tumor of any histological subtype. 
	Stage IIIA Invasion of uterine serosa, adnexa, or both by direct extension or metastasis. 
		Stage IIIA1 Spread to ovary or fallopian tube (except when meeting stage IA3 criteria). 
		Stage IIIA2 Involvement of uterine subserosa or spread through the uterine serosa. 
	Stage IIIB Metastasis or direct spread to the vagina and/or to the parametria or pelvic peritoneum. 
		Stage IIIB1 Metastasis or direct spread to the vagina and/or the parametria. 
		Stage IIIB2 Metastasis to the pelvic peritoneum. 
	Stage IIIC Metastasis to the pelvic or para-aortic lymph nodes or both. 
		Stage IIIC1 Metastasis to the pelvic lymph nodes. 
		Stage IIIC2 Metastasis to para-aortic lymph nodes up to the renal vessels, with or without metastasis to the pelvic lymph nodes. 
Stage IV Spread to the bladder mucosa and/or intestinal mucosa and/or distance metastasis. 
	Stage IVA Invasion of the bladder mucosa and/or the intestinal/bowel mucosa. 
	Stage IVB Abdominal peritoneal metastasis beyond the pelvis. 
	Stage IVC Distant metastasis, including metastasis to any extra- or intra-abdominal lymph nodes above the renal vessels, lungs, liver, brain, or bone
FIGO endometrial cancer stage with molecular classification. Stage designation Molecular findings in patients with early endometrial cancer (Stages I and II after surgical staging) 
Stage IAm_POLEmut: POLEmut endometrial carcinoma, confined to the uterine corpus or with cervical extension, regardless of the degree of LVSI or histological type. 
Stage IICm_p53abn: p53abn endometrial carcinoma confined to the uterine corpus with any or no myometrial invasion, with orwithout cervical invasion, and regardless of the degree of LVSI or histological type.
Good prognosis: pathogenic POLE mutation (POLEmut) 
Intermediate prognosis: mismatch repair deficiency (MMRd)/microsatellite instability and no specific molecular profile (NSMP)
Poor prognosis: p53 abnormal (p53abn)
FIGO Stages III and IV are based on surgical/anatomical findings. The stage category is not modified by molecular classification; however, the molecular classification should be recorded if known. When the molecular classification is known, it should be recorded as Stage IIIm or Stage IVm with the appropriate subscript for the purpose of data collection. For example, when molecular classification reveals p53abn, it should be recorded as Stage IIIm_p53abn or Stage IVm_p53abn.

Instructions:
1. Analyze all provided pathological and clinical findings.
2. Re-stage the case strictly according to FIGO 2023 uterine cancer staging guidelines.
3. Incorporate all explicitly stated pathological findings.
4. Apply FIGO 2023 molecular classification rules only when molecular findings are explicitly provided.
5. Do not infer or assume:
   - Molecular subtype
   - Extent of LVSI
   - Any detail unless explicitly specified
6. Use the exact FIGO 2023 notation where applicable, including **substages** and molecular suffixes/subtypes explicitly.
7. If a case satisfies the criteria for multiple substages within the same overall stage, assign the most advanced applicable substage.
8. Return only one final FIGO 2023 stage designation.

Output Format

**Anatomic Stage (FIGO 2023):**

**Molecular-Integrated Stage (FIGO 2023):**

**FIGO 2023 Stage:** 

**Rationale:**

---

<|end|>
<|start|>user<|message|>The key features of the pathology report are:
---

{key_features}

---
<|end|>
<|start|>assistant<|channel|>analysis<|message|>"""

    DISCLAIMER = "⚠️ This tool is for educational purposes only. All staging decisions must be confirmed by a qualified gynecologic oncologist using the full FIGO 2023 guidelines"

    def word_count(text):
        return len(text.split())


    def load_keyinfo(key_info):
        report = ""
        key_info = re.sub(r"\n```File Name: TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}```\n\n?", '', key_info, flags=re.MULTILINE)
        if data_args.process_findings:
            report= IMP_FINDINGS.format(cur_date = time.strftime('%Y-%m-%d'), key_features = key_info)
        elif data_args.extent:
            report= EXTENT.format(cur_date = time.strftime('%Y-%m-%d'), key_features = key_info)
        elif data_args.restage:
            if data_args.confined:
                report= STAGING_CONFINED.format(cur_date = time.strftime('%Y-%m-%d'), key_features = key_info)
            elif data_args.metastasis:
                report= STAGING_METASTASIZED.format(cur_date = time.strftime('%Y-%m-%d'), key_features = key_info)
            elif data_args.base:
                report= BASE_STAGING.format(cur_date = time.strftime('%Y-%m-%d'), key_features = key_info)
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
    
    def check_result(content, actual_stage, correction_stage = 'UND'):
        content = content.replace('*', '')
        content = content.replace("<sub>","")
        content = content.replace("</sub>","")
        content = content.replace("_", '')
        content = content.replace('\\n','\n')
        content = content.replace('\\', '')
        content = content.replace("\u2011","-")
        content = content.replace("\u00A0"," ")
        content = content.replace("&nbsp;"," ")
        content = content.replace("\u202f", " ")
        content = content.replace('MolecularModifier','Molecular-Integrated')
        pattern = re.compile(
            r"(?i:"
            r"Anatomic\s+Stage\s*\(FIGO\s*2023\)|"
            r"Molecular[-‐‑–—\s]*Integrated\s+Stage\s*\(FIGO\s*2023\)|"
            r"FIGO\s*2023\s+Stage"
            r")"
            r"[ \t]*:[\s*]*"                          # colon, then any whitespace/newlines/stray *
            r"(?:(?i:Stage)[ \t]+)?"                  # optional "Stage "
            r"([IV]+)"                                # roman numeral
            r"(?:[ \t]?([A-Ca-c][0-9]?(?:m[A-Za-z0-9]+)?))?"
            r"(?![A-Za-z0-9])"
        )

        stages = [
            roman + suffix[:1].upper() + suffix[1:]
            for roman, suffix in pattern.findall(content)
        ]

        mapping = {'1':'I', '2' : 'II', '3' : 'III', '4' : 'IV'}
        actual_stage = mapping.get(actual_stage[0], actual_stage[0]) + actual_stage[1:]
        match = next(
            (stage for stage in stages[:3] if actual_stage == stage),
            None
        )

        val = 1 if match else 0
        if val == 0:
            stages1 = [
                stage.strip()[:-1] if stage.endswith(("1", "2", "3")) else stage
                for stage in stages[:3]
            ]
            
            if actual_stage.endswith(("1", "2", "3")):
                actual_stage1 = actual_stage[:-1]
            else:
                actual_stage1 = actual_stage
            match = next(
                (stage for stage in stages1[:3] if actual_stage1 == stage),
                None
            )

            val = 1 if match else 0
        if match:
            return {'Prediction':stages[:3], 'Actual stage': actual_stage, 'Predicted stage': match, 'Accuracy': val}
        else:
            if stages:
                return {'Prediction':stages[:3], 'Actual stage': actual_stage, 'Predicted stage': re.sub(r"[^A-Za-z0-9\s]", "", stages[0]), 'Accuracy': val}
            else:
                return {'Prediction':stages[:3], 'Actual stage': actual_stage, 'Predicted stage': 'UND', 'Accuracy': val}

    def write_result(root, output, filename, actual_stage=None):
        mode = 'w'
        if not os.path.exists(root):
            os.makedirs(root)
        logger.info(f'Writing to {root}, {filename}')
        if data_args.process_findings:
            dir = root + "/misc"
            root = root + '/main'
            logger.info(f'Writing to {root}, {filename}')
            with open(root + f"/{filename}_processed_info.md", mode) as file:
                file.write(f"\n\n```File Name: {filename}```\n\n")
                file.write(output.split('assistantfinal')[-1])
            with open(dir + f"/{filename}_findings_processed_cot.txt", 'w') as file:
                file.write(output.split('assistantfinal')[0].split('<|channel|>analysis')[-1])
        elif data_args.extent:
            with open(root + f"/{filename}_extent.md", mode) as file:
                file.write(f"\n\n```File Name: {filename}```\n\n")
                file.write(output.split('assistantfinal')[-1])
            with open(root + f"/{filename}_extent_cot.txt", 'a') as file:
                file.write(output.split('assistantfinal')[0].split('<|start|>assistant<|message|>')[-1])
        elif data_args.restage:
            with open(root + f"/{filename}_restage.md", mode) as file:
                file.write(f"\n\n```File Name: {filename}```\n\n")
                file.write(output.split('assistantfinal')[-1])
            with open(root + f"/{filename}_restage_cot.txt", mode) as file:
                file.write(output.split('assistantfinal')[0].split('<|start|>assistant<|message|>')[-1])
            type = "base" 
            if knn_args.retomaton:
                type = f"reto_{knn_args.lmbda}"
            else:
                type = "llm"
            to_path =  f"{root}/perf_{type}.csv"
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
        molec_text = """
        
**Molecular Classification:**"""

        for key,value in updates.items():
            molec_text+= f"""  
- {key}: {value}"""

        return text_block+molec_text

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
        batch_size = 3
        num_beams = 5
        tokenizer.padding_side='left'

        
        text_generator = pipeline("text-generation", model=model, tokenizer=tokenizer)
        if data_args.restage or data_args.extent:
            # ext = "old_stage_info.md"
            ext = "processed_info.md"
        if data_args.process_findings:
            ext = "key_info.md"

        if data_args.train_file:
            file_df = pd.read_csv(data_args.train_file, header='infer')
            # file_df = file_df.head(3)
            file_df = file_df.fillna('UND')
            num_files = file_df.shape[0]

        f = find_files(data_args.input_dir, ext)
        prompt_names = []
        file_name_list = []
        key_info = []
        task = "Restaging" if data_args.restage else "Post processing"
        failed = 0
        
        data_args.op_dir = f"{data_args.op_dir}_{knn_args.lmbda}" if knn_args.retomaton else data_args.op_dir
        for idx, row in file_df.iterrows():
            try:
                file_name = row['Numerical identifer']
                # if file_name not in ['TCGA-AX-A1CR', 'TCGA-B5-A11I', 'TCGA-D1-A15X', 'TCGA-AP-A05P', 'TCGA-AP-A0LJ', 'TCGA-AP-A0LL']:
                #     continue
                stage = row['2023 FIGO stage postop']
                # if stage not in ['1B', '2B']:
                #     # logger.info(f"{file_name} is a {stage}")
                #     continue
                file = data_args.input_dir + '/' + file_name + '_' + ext
                if data_args.process_findings:
                    output_file = os.path.join(
                        data_args.op_dir+'/main',
                        f"{file_name}_processed_info.md"
                    )
                elif data_args.restage:
                    output_file = os.path.join(
                        data_args.op_dir,
                        f"{file_name}_restage.md"
                    )
                elif data_args.extent:
                    output_file = os.path.join(
                        data_args.op_dir,
                        f"{file_name}_extent.md"
                    )
                # logger.info(output_file)
                if output_file:
                    if os.path.exists(output_file) and not data_args.retry:
                        logger.info(f"Skipping {output_file}, already processed")
                        continue
                if file not in f:
                    print(file, "not found")
                    continue
                read_file = open(file, 'r').read()
                read_file = read_file.replace('&nbsp;','')
                if row['Molecular analysis of tumor performed? (1=yes, 0=no)'] != '0' and row['Molecular analysis of tumor performed? (1=yes, 0=no)'] != 'UND' and row['Molecular categorization (0=null, 1=p53, 2=MMRd, 3=NSMP, 4=POLE)']!= 'UND' and data_args.restage:
                    read_file = update_molecular_section(read_file, row['Molecular categorization (0=null, 1=p53, 2=MMRd, 3=NSMP, 4=POLE)'])
                start = datetime.datetime.now()
                key_info.append(load_keyinfo(read_file))
                file_name_list.append(file_name)
                print(f"Fetched file: {file_name}")
                if (len(file_name_list)==batch_size or idx == file_df.shape[0]-1):# or data_args.report:
                    if data_args.process_findings: logger.info(f"Processing key info from {idx+1}/{num_files}: {file_name_list}.")
                    elif data_args.restage: logger.info(f"Restaging from key info {idx+1}/{num_files}: {file_name_list}.")
                    elif data_args.extent: logger.info(f"Estimating extent from key info {idx+1}/{num_files}: {file_name_list}.")
                    max_new_tokens = 4096 
                    output = text_generator(key_info, 
                        batch_size = batch_size, 
                        max_new_tokens=max_new_tokens,
                        num_beams = num_beams, 
                        temperature = 0.2,
                        top_p = 0.9,
                        repetition_penalty = 2.0,
                        early_stopping =  True,
                    )
                    for op_idx,op in enumerate(output):
                        if 'assistantfinal' not in op[0]['generated_text']:
                            logger.error(op[0]['generated_text'])
                            logger.error(f"Step incomplete")
                            failed+=1
                            continue
                        if data_args.process_findings:
                            key_findings = op[0]['generated_text']
                            logger.info(f"Key findings processed\n {key_findings.split('assistantfinal')[-1]}")
                            write_result(data_args.op_dir, key_findings,  file_name_list[op_idx])
                        elif data_args.restage:
                            restaged = op[0]['generated_text']
                            logger.info(f"Restaged\n {restaged.split('assistantfinal')[-1]}")
                            actual_stage = file_df[file_df['Numerical identifer'] == file_name_list[op_idx]]['2023 FIGO stage postop'].values[0]
                            print(f"actual stage: {actual_stage}")
                            write_result(data_args.op_dir, restaged, file_name_list[op_idx], actual_stage)
                            prompt_names.append(file_name_list[op_idx])
                        elif data_args.extent:
                            extent = op[0]['generated_text']
                            write_result(data_args.op_dir, extent, file_name_list[op_idx])
                    file_name_list = []
                    key_info = []
                    # break
            except Exception as e:
                # raise e
                file_name_list = []
                key_info = []
                logger.error(f"{e}")
                failed+=2
                continue
            logger.info(f"That took {datetime.datetime.now()-start}s")

        if len(file_name_list)>0:
            max_new_tokens = 4196
            if data_args.process_findings: logger.info(f"Processing key info from {idx+1}/{num_files}: {file_name_list}.")
            if data_args.restage: logger.info(f"Restaging from key info {idx+1}/{num_files}: {file_name_list}.")
            if data_args.extent: logger.info(f"Estimating extent from key info {idx+1}/{num_files}: {file_name_list}.")
            # logger.info(key_info)
            output = text_generator(key_info, 
                batch_size = batch_size, 
                max_new_tokens=max_new_tokens,
                num_beams = num_beams, 
                repetition_penalty = 2.0,
                temperature = 0.2,
                top_p = 0.9,
                early_stopping =  True,
            )
            # print(output)
            for op_idx,op in enumerate(output):
                if 'assistantfinal' not in op[0]['generated_text']:
                    logger.error(op[0]['generated_text'])
                    logger.error(f"Step incomplete")
                    failed+=1
                    continue
                if data_args.process_findings:
                    key_findings = op[0]['generated_text']
                    logger.info(f"Key findings processed\n {key_findings.split('assistantfinal')[-1]}")
                    write_result(data_args.op_dir, key_findings,  file_name_list[op_idx])
                elif data_args.restage:
                    restaged = op[0]['generated_text']
                    logger.info(f"Restaged\n {restaged.split('assistantfinal')[-1]}")
                    actual_stage = file_df[file_df['Numerical identifer'] == file_name_list[op_idx]]['2023 FIGO stage postop'].values[0]
                    print(f"actual stage: {actual_stage}")
                    write_result(data_args.op_dir, restaged, file_name_list[op_idx], actual_stage)
                    prompt_names.append(file_name_list[op_idx])
                elif data_args.extent:
                    extent = op[0]['generated_text']
                    write_result(data_args.op_dir, extent, file_name_list[op_idx])
        requests.post("https://ntfy.sh/endo", data=f"{task} {num_files-failed}/{num_files} complete 😀".encode(encoding='utf-8'))
    time = datetime.datetime.now()

    
    if knn_args.build_index:
        knn_wrapper.build_index()

    if knn_args.cluster_dstore:
        knn_wrapper.cluster_dstore(num_clusters=knn_args.num_clusters, sample_size=knn_args.sample_size, model=model)
    
    if knn_wrapper is not None:
        knn_wrapper.break_out()

if __name__ == "__main__":
    main()

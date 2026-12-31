import pandas as pd
import csv
import os
import re
from pathlib import Path

# pattern = r'^(I{1,3}|IV)([A-Za-z]+?)([0-9A-Za-z]*?)(?:_([A-Za-z0-9]+))?$'
pattern = r'^(IV|I{1,3})([A-Z]+?)([0-9A-Za-z]*?)$'

def parse_stage(value):
    match = re.match(pattern, value)
    if not match:
        print("nope")
        return None
    
    stage = match.group(1) or None
    letter = match.group(2) or None
    extra = match.group(3) or None
        
    # molecular = match.group(4) or None

    if extra == "":
        extra = None
    
    # print(stage, letter, extra)

    return {
        "stage": stage,
        "letter": letter,
        "extra": extra,
        # "molecular": molecular,
    }


def stage_score(actual, predicted):
    pred = parse_stage(predicted.replace('_',''))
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
        # print(gold[key])
        if gold[key] is not None:
            actual_components.append(key)
            if pred[key] == gold[key]:
                matched_components += 1

    # If actual only has main stage
    if not actual_components:
        return 1.0

    # Partial score: stage matched, now score remaining actual components
    # print(f"{(matched_components)} / {(len(actual_components))}")
    return (matched_components) / (len(actual_components))

def calculate_perf(out_folder, file_path, output_path, scan_path):
    if not os.path.exists(scan_path):
        print(f'Scan path: {scan_path} does not exists')
        return
    if not os.path.exists(out_folder):
        os.mkdir(out_folder)
    
    file_df = pd.read_csv(file_path, header='infer')
    # file_df = file_df[~file_df['2023 FIGO stage postop'].str.contains('m', na=False)].reset_index(drop=True)
    file_df = file_df.fillna('UND')
    file_list = file_df['Numerical identifer'].tolist()
    # print(file_df.shape)
    df = pd.DataFrame(columns=["File", "Actual Stage", "Predicted", "Accuracy", "Correction", "Accuracy"])

    files = []
    total = 0
    corrected_total = 0
    file_count = 0
    with open(output_path, mode='w', newline='', encoding='utf-8') as csv_file:
        # print("writing output")
        writer = csv.DictWriter(csv_file, fieldnames=['File', 'Prediction', 'Actual stage', 'Predicted stage', 'Accuracy'])
        writer.writeheader()
        for dirpath, dirnames, filenames in os.walk(scan_path): #f"/data/rushitha/cancer/qwen-ocr/{rep_path}"
            for filename in filenames:
                # print(dirpath, filename)
                if filename.endswith("restage.md"):
                    # print(dirpath, filename)
                    if filename[:12] not in file_list:
                        continue
                    if ('base' in dirpath or 'reto' in dirpath or 'main' in dirpath) and option == 1:
                        continue
                    if 'lm' in dirpath or 'claude' in dirpath or 'new' in dirpath:
                        dir = dirpath.split("/")[-2]
                    else:
                        dir = dirpath.split("/")[-1]
                    with open(os.path.join(dirpath, filename), "r") as f:
                        content = f.read()
                    if len(content.split())>600:
                        print(dirpath+'/'+filename,'incomplete')
                        continue
                    actual_stage = file_df[file_df['Numerical identifer'] == filename[:12]]['2023 FIGO stage postop'].values[0]
                    file_count+=1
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
                    stage = re.search(r"FIGO2023Stage\s*:\s*(\w+)", content)
                    # if filename[:12] == 'TCGA-AP-A0LO': print(content)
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

                    matches = pattern.findall(content)

                    stages = [
                        roman + suffix[:1].upper() + suffix[1:]
                        for roman, suffix in pattern.findall(content)
                    ]
                    # print(stages[:3])
                    # print(content)
                    
                    # correction_stage = correction_df[correction_df['File'] == filename[:12]]['Correction'].values[0]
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
                        # print(file_count, filename, stages[:3], actual_stage,match, val)

                        writer.writerow({'File': filename[:12], 'Prediction':stages[:3], 'Actual stage': actual_stage, 'Predicted stage': match, 'Accuracy': val})
                    else:
                            if stages:
                                writer.writerow({'File': filename[:12], 'Prediction':stages[:3], 'Actual stage': actual_stage, 'Predicted stage': re.sub(r"[^A-Za-z0-9\s]", "", stages[0]), 'Accuracy': val})
                            else:
                                writer.writerow({'File': filename[:12], 'Prediction':stages[:3], 'Actual stage': actual_stage, 'Predicted stage': 'UND', 'Accuracy': val})
                    total+=val
    if file_count==0: 
        print(f'no files found in {scan_path}')
        return -1
    if set: 
        print(f"type {output_path} #files = {file_count}, Average Accuracy = {total/95} corrected_average = {(total+corrected_total)/95}")
        return total/95
    else: 
        print(f"type {output_path} #files = {file_count}, Average Accuracy = {total/100} corrected_average = {(total+corrected_total)/100}")
        return total/100

sets = [False, True] #0  prompt 1  test
options = [2] # 0 base 1 ins 2 insreto 3 base reto 4 ins2 5 ins2reto 6 unifreto 7 unif 8 abstain
lmbdas = [0.15, 0.3, 0.2, 0.25]

out_folder = 'accuracy/jbhi'
for set in sets:
    for option in options:
        if set:
            # test set
            file_path = "bibm_test_fin.csv"
            correction_path = "accuracy/misc/bibm_test_correction.csv"
        else:
            # prompt set
            file_path = "bibm.csv"
            correction_path = 'accuracy/misc/bibm_prompt_correction.csv'
        if set and option == 0: #base
            output_path = f'{out_folder}/bibm_test_base.csv'
            scan_path = "jbhi_test/base_llm"
            calculate_perf(out_folder, file_path, output_path, scan_path)
        elif set and option == 1: #icl
            output_path = f'{out_folder}/bibm_test_uno.csv'
            scan_path = f"jbhi_test/uno_llm"
            calculate_perf(out_folder, file_path, output_path, scan_path)
        elif set and option == 2: #iclreto
            for lmbda in lmbdas:
                output_path = f'{out_folder}/bibm_test_dual_reto_{lmbda}.csv'
                scan_path = f"jbhi_test/dual_{lmbda}"  #retovanilla31350_0.3 retovanilla32149_0.3
                calculate_perf(out_folder, file_path, output_path, scan_path)
        elif set and option == 3: #reto
            for lmbda in lmbdas:
                output_path = f'{out_folder}/bibm_test_base_reto_{lmbda}.csv'
                scan_path = f"jbhi_test/retobasev_{lmbda}"
                calculate_perf(out_folder, file_path, output_path, scan_path)
        elif set and option == 4: #iclreto
            output_path = f'{out_folder}/bibm_test_ins2.csv'
            scan_path = f"jbhi_test/vanilla"
            calculate_perf(out_folder, file_path, output_path, scan_path)
        elif set and option == 5: #reto
            for lmbda in lmbdas:
                output_path = f'{out_folder}/bibm_test_ins2_reto_{lmbda}.csv'
                scan_path = f"jbhi_test/retovanilla_{lmbda}"
                calculate_perf(out_folder, file_path, output_path, scan_path)
        elif set and option == 6: #reto
            for lmbda in lmbdas:
                output_path = f'{out_folder}/bibm_test_unif_reto_{lmbda}.csv'
                scan_path = f"jbhi_test/retounif_{lmbda}"
                calculate_perf(out_folder, file_path, output_path, scan_path)
        elif set and option == 7: #iclreto
            output_path = f'{out_folder}/bibm_test_unif.csv'
            scan_path = f"jbhi_test/unif"
            calculate_perf(out_folder, file_path, output_path, scan_path)
        elif set and option == 8: #reto
            for lmbda in lmbdas:
                output_path = f'{out_folder}/test_with_ins_reto_{lmbda}.csv'
                scan_path = f"jbhi_test/with_ins_reto_{lmbda}"
                calculate_perf(out_folder, file_path, output_path, scan_path)
        elif set and option == 9: #reto
            for lmbda in lmbdas:
                output_path = f'{out_folder}/test_no_ins_reto_{lmbda}.csv'
                scan_path = f"jbhi_test/no_ins_reto_{lmbda}"
                calculate_perf(out_folder, file_path, output_path, scan_path)
        elif set and option == 10: #reto
            for lmbda in lmbdas:
                output_path = f'{out_folder}/test_unif_reto_{lmbda}.csv'
                scan_path = f"jbhi_test/comb_reto_{lmbda}"
                calculate_perf(out_folder, file_path, output_path, scan_path)
        elif not set and option == 0: #base
            output_path = f'{out_folder}/bibm_prompt_base.csv'
            scan_path = "jbhi_prompt/basev"
            calculate_perf(out_folder, file_path, output_path, scan_path)
        elif not set and option == 1: #icl
            output_path = f'{out_folder}/bibm_prompt_ins.csv'
            scan_path = f"jbhi_prompt/extent"
            calculate_perf(out_folder, file_path, output_path, scan_path)
        elif not set and option == 2: #reto
            for lmbda in lmbdas:
                output_path = f'{out_folder}/bibm_dev_dual_reto_{lmbda}.csv'
                scan_path = f"jbhi_prompt/dual_{lmbda}"  #retovanilla31350_0.3
                calculate_perf(out_folder, file_path, output_path, scan_path)
        elif not set and option == 3: #reto
            for lmbda in lmbdas:
                output_path = f'{out_folder}/bibm_prompt_base_reto_{lmbda}.csv'
                scan_path = f"jbhi_prompt/retobasev_{lmbda}"
                calculate_perf(out_folder, file_path, output_path, scan_path)
        elif not set and option == 4: #iclreto
            output_path = f'{out_folder}/bibm_prompt_ins2.csv'
            scan_path = f"jbhi_prompt/vanilla"
            calculate_perf(out_folder, file_path, output_path, scan_path)
        elif not set and option == 5: #reto
            for lmbda in lmbdas:
                output_path = f'{out_folder}/bibm_prompt_ins2_reto_{lmbda}.csv'
                scan_path = f"jbhi_prompt/retovanilla_{lmbda}"
                calculate_perf(out_folder, file_path, output_path, scan_path)
        elif not set and option == 6: #reto
            for lmbda in lmbdas:
                output_path = f'{out_folder}/bibm_prompt_unif_reto_{lmbda}.csv'
                scan_path = f"jbhi_prompt/retounif_{lmbda}"
                calculate_perf(out_folder, file_path, output_path, scan_path)
        elif not set and option == 7: #iclreto
            output_path = f'{out_folder}/bibm_prompt_unif.csv'
            scan_path = f"jbhi_prompt/unif"
            calculate_perf(out_folder, file_path, output_path, scan_path)
        elif not set and option == 8: #reto
            for lmbda in lmbdas:
                output_path = f'{out_folder}/dev_with_ins_reto_{lmbda}.csv'
                scan_path = f"jbhi_prompt/with_ins_reto_{lmbda}"
                calculate_perf(out_folder, file_path, output_path, scan_path)
        elif not set and option == 9: #reto
            for lmbda in lmbdas:
                output_path = f'{out_folder}/dev_no_ins_reto_{lmbda}.csv'
                scan_path = f"jbhi_prompt/no_ins_reto_{lmbda}"
                calculate_perf(out_folder, file_path, output_path, scan_path)


            
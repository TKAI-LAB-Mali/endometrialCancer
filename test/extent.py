import pandas as pd
import csv
import os
import re
from pathlib import Path

file_path = "bibm.csv"
output_path = "accuracy/extentPrompt0821.csv"
scan_path = "bibm_prompt/main"
option = 1
file_df = pd.read_csv(file_path, header='infer')
# file_df = file_df[~file_df['2023 FIGO stage postop'].str.contains('m', na=False)].reset_index(drop=True)
file_df = file_df.fillna('UND')
file_list = file_df['Numerical identifer'].tolist()
print(file_df.shape)
df = pd.DataFrame(columns=["File", "Actual Stage", "Predicted", "Accuracy", "Correction", "Accuracy"])

files = []
total = 0
corrected_total = 0
file_count = 0
with open(output_path, mode='w', newline='', encoding='utf-8') as csv_file:
    # print("writing output")
    writer = csv.DictWriter(csv_file, fieldnames=['File', 'possible_stage'])
    writer.writeheader()
    # for rep_path in file_df['path'].tolist():
        # print(f"/data/rushitha/cancer/{rep_path}")
    for dirpath, dirnames, filenames in os.walk(scan_path): #f"/data/rushitha/cancer/qwen-ocr/{rep_path}"
        dir1 = dirpath.split("/")[-1]
        for filename in filenames:
            # print(dirpath, filename)
            if filename.endswith("extent.md"):
                if filename[:12] not in file_list:
                    continue
                if ('base' in dirpath or 'reto' in dirpath) and option == 1:
                    continue
                if 'reto' in dir1 or 'lm' in dirpath or 'claude' in dirpath or 'new' in dirpath:
                    dir = dirpath.split("/")[-2]
                else:
                    dir = dirpath.split("/")[-1]
                with open(os.path.join(dirpath, filename), "r") as f:
                    content = f.read()
                if len(content.split())>600:
                    print(dirpath+'/'+filename,'incomplete')
                    # Path(dirpath+'/'+filename).unlink(missing_ok=True)
                    continue
                content = content.replace("*","")
                # print(content)
                # print(filename)
                stage = re.search(r"Possible Stage:\s*(.+)", content).group(1)
                stage = stage.upper().replace('STAGE','')
                stage = stage.strip()
                actual_stage = file_df[file_df['Numerical identifer'] == filename[:12]]['2023 FIGO stage postop'].values[0]
                mapping = {'1':'I', '2' : 'II', '3' : 'III', '4' : 'IV'}
                actual_stage = mapping.get(actual_stage[0], actual_stage[0]) + actual_stage[1:]
                print(filename, stage, actual_stage)
                writer.writerow({'File': filename[:12], 'possible_stage':stage})
                
# print(f"#files = {file_count}, Average Accuracy = {total/file_count} corrected_average = {(total+corrected_total)/file_count}")
            
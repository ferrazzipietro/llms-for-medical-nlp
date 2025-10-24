import pandas as pd
import numpy as np
import pandas as pd
import os
import re

split = 'test'


results_dir_path = 'results_pretrain_BASELINE'

objective_metric_file_name = 'test_metrics.json'

def to_one_line(dataframe):
    """
    Convert a list of strings to a single string with each line separated by a space.
    """
    df_reset = dataframe.reset_index().rename(columns={'index': 'metric'})
    df_long = pd.melt(df_reset, id_vars=['metric'], 
                    var_name='task', value_name='value')
    df_long = df_long.dropna()
    df_long['task_metric'] = df_long['task'] + '_' + df_long['metric']
    df_long = df_long.pivot(index='metric', columns='task_metric', values='value')
    df_long = df_long.reset_index()
    merged_df = pd.DataFrame(columns=df_long.columns)
    merged_row = {}
    for column in df_long.columns:
        if column in ['task_metric', 'metric']:
            merged_row[column] = 'value'
        else:
            # Find first non-NaN value for this column
            non_nan_values = df_long[column].dropna().values
            if len(non_nan_values) > 0:
                merged_row[column] = non_nan_values[0]
            else:
                merged_row[column] = np.nan
    merged_df = pd.DataFrame([merged_row])
    merged_df.drop(columns=['metric'], inplace=True)
    return merged_df


shots_dir =     {d:[] for d in os.listdir(results_dir_path) if os.path.isdir(os.path.join(results_dir_path, d))}
for sh_dir_name in shots_dir.keys():
    full_path = os.path.join(results_dir_path, sh_dir_name)
    shots_dir[sh_dir_name] = {el:[ '/'.join([full_path, el, model, split, objective_metric_file_name]) for model in os.listdir(os.path.join(full_path, el)) ] for el in os.listdir(full_path)}

all_files = [p for paths in shots_dir.values() for path in paths.values() for p in path]

all_models_data = []
all_files_processed = []
for file in all_files:
    print('Processing run:', file)
    try:
        d = pd.read_json(file)
        d = to_one_line(d)
        d.index = [file]
        all_models_data.append(d)
        all_files_processed.append(file)
    except FileNotFoundError as e:
        try:
            file = file.replace('test/','')
            print(f"WARNING: File not found, trying to load {file} instead.")
            d = pd.read_json(file)
            d = to_one_line(d)
            d.index = [file]
            all_models_data.append(d)
            all_files_processed.append(file)
        except FileNotFoundError as e:
            print(f"WARNING: File not found.")

final_data = pd.concat(all_models_data)
print('final_data.columns:', final_data.columns)
print(final_data.head(3))
cols_to_keep = [col for col in final_data.columns if 'accuracy' in col.lower() or 'f1' in col.lower()] #  and 'medicos' not in col.lower() and 'diann_2018_nertag' not in col.lower()]
final_data = final_data[cols_to_keep]

def safe_mean(series):
    return np.nanmean(series) if series!=[] else np.nan
final_data['AVG'] = final_data.apply(lambda x: safe_mean([x[col] for col in final_data.columns if 'f1' in col.lower() or 'accuracy' in col.lower()]), axis=1)
final_data['qa_accuracy_average'] = final_data.apply(lambda x: safe_mean([x[col] for col in final_data.columns if 'accuracy' in col.lower() and 'qa' in col.lower()]), axis=1)
final_data['ner_f1_average']      = final_data.apply(lambda x: safe_mean([x[col] for col in final_data.columns if 'f1' in col.lower() and 'ner' in col.lower() ]), axis=1)
final_data['crf_f1_average']      = final_data.apply(lambda x: safe_mean([x[col] for col in final_data.columns if 'f1' in col.lower() and 'crf' in col.lower() ]), axis=1)
# final_data['en_average']  = final_data.apply(lambda x: safe_mean([x[col] for col in final_data.columns if '_en_' in col.lower()]), axis=1)
# final_data['it_average']  = final_data.apply(lambda x: safe_mean([x[col] for col in final_data.columns if '_it_' in col.lower()]), axis=1)
# final_data['es_average']  = final_data.apply(lambda x: safe_mean([x[col] for col in final_data.columns if '_es_' in col.lower()]), axis=1)
try: 
    final_data['n_shots'] = final_data.apply(lambda x: int(x.name.split('/')[1][6:]), axis=1)
except ValueError:
    print("WARNING: Could not extract n_shots from file names. Setting to NaN.")
    final_data['n_shots'] = np.nan
    pass

columns_with_english = [col for col in final_data.columns if '_en_' in col.lower()]
if columns_with_english != []:
    final_data.drop(columns=columns_with_english, inplace=True)
final_data['model']   = final_data.apply(lambda x: x.name.split('/')[3], axis=1)
final_data['family']  = final_data.apply(lambda x: x.model.split('-')[0], axis=1)
def find_first_number_before_b_dash(text):
    pattern = r'(\d+(?:\.\d+)?)[Bb](?:[_-]|$)'
    match = re.search(pattern, text)
    if match:
        return match.group(1)  # Return just the captured number
    return None
final_data['size'] = final_data.apply(lambda x: find_first_number_before_b_dash(x.model), axis=1)
final_data['force_json'] = [path.split('/')[2].split('_')[-1] for path in all_files_processed]
final_data = final_data.sort_values(by=['model', 'n_shots', 'force_json'])
final_data = final_data.reindex(columns=['model', 'family', 'size', 'n_shots', 'force_json'] + [col for col in final_data.columns if col not in ['n_shots', 'model', 'family', 'size', 'force_json']])
final_data.to_excel(f'{results_dir_path}/all_models_{split}.xlsx', index=True)
print(f"\nSaved all results to {results_dir_path}/all_models_{split}.xlsx")
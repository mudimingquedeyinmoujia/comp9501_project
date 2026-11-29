import pandas as pd
from typing import List, Union
import json
import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

def save_dic(dic_info, save_path):
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(dic_info, f, ensure_ascii=False, indent=4)
    print(f'dic saved to {save_path}')

def get_time_str():

    current_time = datetime.datetime.now()
    time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
    return time_str


def filter_csv_dry(csv_list: Union[str, List[str]], filter_query: str = None, sample_num: int = None) -> dict:
    
    ret_dic={}
    ret_dic['filter_query']=filter_query
    
    if isinstance(csv_list, str):
        csv_list = [csv_list]
        
    if not csv_list:
        ret_dic['error'] = 'no csv'
        return ret_dic, None
    
    ret_dic['csv_list']=csv_list
    dfs = []
    
    for path in csv_list:
        try:
            print(f'reading ... {path}')
            df_temp = pd.read_csv(path)
            dfs.append(df_temp)
        except Exception as e:
            print(f"Warning, reading {path} failed: {e}")

    if not dfs:
        print("error, can not read any csv")
        ret_dic['error'] = 'no csv'
        return ret_dic, None

    try:
        
        df = pd.concat(dfs, ignore_index=True)
        
        if filter_query:
            print(f'before filter: {len(df)} items')
            print(f'filter rule: {filter_query}')
            ret_dic['all_items'] = len(df)
            df = df.query(filter_query)
            print(f'after filter: {len(df)} items')
            ret_dic['filtered_items'] = len(df)
            if sample_num is not None:
                if len(df) == 0:
                    raise Exception('Can not sample since no df items')
                df = df.sample(n=sample_num, random_state=None)
                ret_dic['sampled_items'] = len(df)
            
        return ret_dic, df
        
    except Exception as e:
        print(f"data process wrong: {e}")
        ret_dic['error'] = str(e)
        return ret_dic, None


def plot_all_numeric_histograms(output_file_dir, input_csv_path=None, df=None,
                                clip_upper_quantile=0.95, clip_lower_quantile=None,
                                log_x=False, n_bins=50, annotate_top_n=10):
    """
    plot all the data colume (to .png)

    params:
    output_file_dir (str): output path
    input_csv_path (str, ): input csv
    df (pd.DataFrame, ): directly pandas DataFrame。
    clip_upper_quantile (float, )
    clip_lower_quantile (float, )
    log_x (bool, )
    n_bins (int, )
    annotate_top_n (int, )
    """
    data = _load_data(input_csv_path, df)
    if data is None:
        return

    if not os.path.exists(output_file_dir):
        os.makedirs(output_file_dir)

    sns.set_theme(style="whitegrid", palette="muted")

    numeric_cols = data.select_dtypes(include=['number']).columns.tolist()
    if not numeric_cols:
        print("no values")
        return

    int_count, float_count = 0, 0
    for col in numeric_cols:
        col_data = data[col].dropna()
        if len(col_data) == 0:
            continue

        is_int_col = pd.api.types.is_integer_dtype(data[col].dtype) or (col_data % 1 == 0).all()

        _plot_single_histogram(
            col=col,
            col_data=col_data,
            output_file_dir=output_file_dir,
            clip_upper_quantile=clip_upper_quantile,
            clip_lower_quantile=clip_lower_quantile,
            log_x=log_x,
            is_float=not is_int_col,
            n_bins=n_bins,
            annotate_top_n=annotate_top_n,
        )

        if is_int_col:
            int_count += 1
        else:
            float_count += 1

    print(f"\nall col plot done, process int col: {int_count}, float col {float_count}")



def _load_data(input_csv_path, df):
    """load data, use DataFrame。"""
    if df is None and input_csv_path is None:
        raise ValueError("wrong, must provide 'input_csv_path' or 'df' ")
    if df is not None:
        return df.copy()
    try:
        return pd.read_csv(input_csv_path)
    except Exception as e:
        print(f"read csv wrong: {e}")
        return None


def _plot_single_histogram(col, col_data, output_file_dir,
                            clip_upper_quantile=0.95, clip_lower_quantile=None,
                            log_x=False, is_float=False,
                            n_bins=50, annotate_top_n=10):
    plt.figure(figsize=(12, 7))

    total_count = len(col_data)
    plot_data = col_data.copy()
    title_suffix = ""

    if clip_upper_quantile is not None:
        upper_bound = plot_data.quantile(clip_upper_quantile)
        plot_data = plot_data[plot_data <= upper_bound]
        fmt = f"{upper_bound:.4f}" if is_float else f"{int(upper_bound)}"
        title_suffix += f"\n(Upper Clip {clip_upper_quantile*100:.0f}%: ≤ {fmt})"


    if clip_lower_quantile is not None and is_float:
        lower_bound = plot_data.quantile(clip_lower_quantile)
        plot_data = plot_data[plot_data >= lower_bound]
        fmt = f"{lower_bound:.4f}"
        title_suffix += f"\n(Lower Clip {clip_lower_quantile*100:.0f}%: ≥ {fmt})"

    if log_x:
        plot_data = plot_data[plot_data > 0]
        title_suffix += "\n(X-Axis: Log Scale, >0 only)"

    if len(plot_data) == 0:
        print(f" skip '{col}' since no data")
        plt.close()
        return

    min_val = plot_data.min()
    max_val = plot_data.max()

    if is_float:

        if log_x:
            bins = np.logspace(np.log10(min_val), np.log10(max_val), n_bins)
        else:
            bins = np.linspace(min_val, max_val, n_bins)

        ax = sns.histplot(plot_data, bins=bins, kde=True, color='salmon', edgecolor='black', alpha=0.75)
        if log_x:
            ax.set_xscale('log')


        patches_with_height = [(p, p.get_height()) for p in ax.patches if p.get_height() > 0]
        top_patches = sorted(patches_with_height, key=lambda x: x[1], reverse=True)[:annotate_top_n]
        top_patch_set = {id(p) for p, _ in top_patches}

        max_height = max((h for _, h in patches_with_height), default=0)
        for p in ax.patches:
            height = p.get_height()
            if height > 0 and id(p) in top_patch_set:
                percentage = (height / len(plot_data)) * 100
                ax.annotate(f'{int(height)}\n({percentage:.1f}%)',
                            xy=(p.get_x() + p.get_width() / 2, height),
                            xytext=(0, 5),
                            textcoords="offset points",
                            ha='center', va='bottom',
                            fontsize=8, color='black')

        title_type = "Float"
        val_fmt = f"Min: {min_val:.4f} | Max: {max_val:.4f} | Mean: {plot_data.mean():.4f}"

    else:

        if log_x:
            bins = np.logspace(np.log10(min_val), np.log10(max_val), 50)
            ax = sns.histplot(plot_data, bins=bins, kde=False, color='skyblue', edgecolor='black')
            ax.set_xscale('log')
        else:
            ax = sns.histplot(plot_data, bins='auto', kde=True, color='skyblue', edgecolor='black')

        max_height = 0
        for p in ax.patches:
            height = p.get_height()
            if height > 0:
                if height > max_height:
                    max_height = height
                percentage = (height / len(plot_data)) * 100
                ax.annotate(f'{int(height)}\n({percentage:.1f}%)',
                            xy=(p.get_x() + p.get_width() / 2, height),
                            xytext=(0, 5),
                            textcoords="offset points",
                            ha='center', va='bottom',
                            fontsize=9, color='black')

        title_type = "Int"
        val_fmt = f"Min: {int(min_val)} | Max: {int(max_val)}"

    ax.set_ylim(0, max_height * 1.15)

    plt.title(
        f'[{title_type}] Distribution of {col}{title_suffix}\n'
        f'(Plotted: {len(plot_data)}/{total_count} | {val_fmt})',
        fontsize=14, fontweight='bold', pad=15
    )
    plt.xlabel(col, fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.tight_layout()

    safe_col_name = "".join([c if c.isalnum() or c in (' ', '_', '-') else "_" for c in col])
    output_file_path = os.path.join(output_file_dir, f"{safe_col_name}.png")
    plt.savefig(output_file_path, dpi=300)
    plt.close()

    print(f"save png to {output_file_path}")


if __name__ == "__main__":
    pass
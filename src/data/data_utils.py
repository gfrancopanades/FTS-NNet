import pandas as pd
import numpy as np
import math
import time
import os
import matplotlib.pyplot as plt
import seaborn as sns

import sys
# Add parent directory to path to access data_file_names.py
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_file_names import *

def check_and_create_folder(path):
    # Check if the path exists
    if not os.path.exists(path):
        # Create the folder if it doesn't exist
        os.makedirs(path)
        print(f"Folder created at: {path}")
    else:
        print(f"Folder already exists at: {path}")


def get_first_decimal(column):
    """
    Extracts the first decimal digit from a numeric column.
    
    Parameters:
        column (pd.Series): The numeric column from which to extract the first decimal.
    
    Returns:
        pd.Series: A new column with the first decimal digit extracted.
    """
    return ((column * 10) % 10).astype(int)

def processing_geo_vies(folder_dades,file_geo_vies):
    """
    -------- PLOTTING THE HISTOGRAM TO DECIDE THE CURVE CATEGORY THRESHOLD -------
    import matplotlib.pyplot as plt

    # Select a column, for example 'mean_speed'
    column_name = 'radius'

    # Check if the column exists in the DataFrame
    if column_name in df.columns:
        # Drop NaN values before plotting
        data = df[column_name][df[column_name]<10000][df[column_name]>-10000].dropna()
        
        # Plot the histogram
        plt.figure(figsize=(10, 6))
        plt.hist(data, bins=1000, edgecolor='black', alpha=0.7)
        plt.title(f'Histogram of {column_name}')
        plt.xlabel(column_name)
        plt.ylabel('Frequency')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.show()
    else:
        print(f"Column '{column_name}' not found in the DataFrame.")
    """
    print(f"> Importing road geometry BDD...")
    start_time = time.time()

    df = pd.read_csv(os.path.join(folder_dades, file_geo_vies), sep=",", decimal=".", encoding='latin-1')

    # Melt the DataFrame to restructure slope data
    df = df.melt(id_vars=['via', 'pk', 'x', 'y', 'Z', 'rad'], value_vars=['mAsc', 'mDes'], var_name='sen', value_name='slope')

    df['ang_curv'] = np.degrees(np.arctan(100 / df['rad'])).round(decimals=2).abs()
    df['ang_pend'] = np.degrees(np.arcsin(df['slope'] / 100)).round(decimals=2)
    df['ang_pend_pos'] = 0
    df['ang_pend_neg'] = 0
    df['ang_pend_pos'] = df.loc[df['ang_pend']>=0,'ang_pend']
    df['ang_pend_neg'] = df.loc[df['ang_pend']<0,'ang_pend']


    # Store original curvature and slope values
    df['orig_radius'] = df['rad']
    df['orig_slope'] = df['slope']

    # Add a segment number (0-9) to track original positions within each PK
    df['segment'] = get_first_decimal(df['pk'])

    # Modify 'sen' to categorical names
    df['sen'] = df['sen'].replace({'mAsc': 'cre', 'mDes': 'dec'})

    # Round PK values for aggregation
    df['pk_rounded'] = df['pk'].astype(float).round(0).astype(int)

    # Compute curvature cumulative measure
    df['curve_cum'] = (2 * math.pi) / df['rad'].abs()

    # Initialize curve categories
    df['curve_light'] = 0
    df['curve_regular'] = 0
    df['curve_heavy'] = 0

    # Assign curvature categories
    df.loc[df['orig_radius'].abs() <= 300, 'curve_heavy'] = 1
    df.loc[(df['orig_radius'].abs() > 300) & (df['orig_radius'].abs() <= 1300), 'curve_regular'] = 1
    df.loc[(df['orig_radius'].abs() > 1300), 'curve_light'] = 1

    # Assign slope values for aggregation
    df['slope_rise'] = df['slope']
    df['slope_drop'] = df['slope']
    df['slope_cum'] = df['slope'].abs()


    # Aggregate per PK while keeping original values in lists
    df_agg = df.groupby(['via', 'pk_rounded', 'sen']).agg({
        'slope_cum': 'sum',
        'slope_rise': 'max',
        'slope_drop': 'min',
        'curve_light': 'sum',
        'curve_regular': 'sum',
        'curve_heavy': 'sum',
        'curve_cum': 'sum',
        'ang_curv': 'sum',
        'ang_pend_pos': 'sum',
        'ang_pend_neg': 'sum',
        'orig_radius': lambda x: list(x),  # Store list of 10 values
        'orig_slope': lambda x: list(x)
    }).reset_index()

    # Count the number of original segments per PK (each PK should have 10)
    df_num = df.groupby(['via', 'pk_rounded', 'sen'], as_index=False)['segment'].nunique()
    # Merge this count back into df_agg
    df_agg = df_agg.merge(df_num[['via', 'pk_rounded', 'sen', 'segment']], on=['via', 'pk_rounded', 'sen'], how='left')

    # Divide curvature values by the number of original segments
    df_agg[['curve_light', 'curve_regular', 'curve_heavy']] = df_agg[['curve_light', 'curve_regular', 'curve_heavy']].div(df_agg['segment'], axis=0).round(decimals=2)

    # Convert slopes to absolute values
    df_agg['slope_drop'] = df_agg['slope_drop'].abs()
    df_agg['slope_rise'] = df_agg['slope_rise'].abs()
    df_agg['slope_cum'] = df_agg['slope_cum'].abs()

    # Ensure lists have exactly 10 elements per PK (pad with NaN if needed)
    df_agg['orig_radius'] = df_agg['orig_radius'].apply(lambda x: x[:10] if len(x) >= 10 else x + [float('nan')] * (10 - len(x)))
    df_agg['orig_slope'] = df_agg['orig_slope'].apply(lambda x: x[:10] if len(x) >= 10 else x + [float('nan')] * (10 - len(x)))

    # Convert lists to separate columns (pivoting)
    df_pivot = df_agg[['via', 'pk_rounded', 'sen']].copy()
    for i in range(10):
        df_pivot[f'orig_radius_{i}'] = df_agg['orig_radius'].apply(lambda x: x[i])
        df_pivot[f'orig_slope_{i}'] = df_agg['orig_slope'].apply(lambda x: x[i])

    # Merge with aggregated features
    df_final = df_agg.drop(columns=['orig_radius', 'orig_slope']).merge(df_pivot, on=['via', 'pk_rounded', 'sen'], how='left')

    # Rename PK column and return the processed DataFrame
    df_final = df_final.rename(columns={'pk_rounded': 'pk'})

    df_final = df_final.fillna(0)

    return df_final

def processing_cal_mob(folder_dades,file_cal_mob):
    print(f"> Importing special mobility calendar BDD...")
    start_time = time.time()

    df = pd.read_csv(os.path.join(folder_dades,file_cal_mob), sep=",", decimal=".", encoding='latin-1')
    
    df['dat']=pd.to_datetime(df['dat'])
    df['Any']=df.dat.dt.year
    df['mes']=df.dat.dt.month
    df['dia']=df.dat.dt.day
    df=df[['Any','mes','dia','senOpe','pont']].copy()
    df['mob_esp']=1
    df['senOpe']=df['senOpe'].fillna('ambdos')
    df = pd.get_dummies(df, columns=['senOpe', 'pont'])
    df = df.astype(int)
    df.drop_duplicates(inplace=True)

    exec_time=time.time() - start_time
    print(f"Execution ended successfully! Duration: {exec_time:.2f} seconds")
    print("======================================================================")

    return df

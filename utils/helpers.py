"""
Helper functions untuk dashboard Streamlit
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def encode_cyclical(value, max_val):
    """
    Encode nilai cyclical (bulan, hari) menjadi sin/cos
    
    Args:
        value: nilai yang akan diencode
        max_val: nilai maksimum (12 untuk bulan, 365 untuk hari)
    
    Returns:
        tuple: (sin_value, cos_value)
    """
    sin_val = np.sin(2 * np.pi * value / max_val)
    cos_val = np.cos(2 * np.pi * value / max_val)
    return sin_val, cos_val

def calculate_rainfall_category(rainfall_mm):
    """
    Kategorisasi intensitas hujan berdasarkan BMKG
    
    Args:
        rainfall_mm: curah hujan dalam mm
    
    Returns:
        str: kategori hujan
    """
    if rainfall_mm < 0.5:
        return "Tidak Hujan"
    elif rainfall_mm < 20:
        return "Hujan Ringan"
    elif rainfall_mm < 50:
        return "Hujan Sedang"
    elif rainfall_mm < 100:
        return "Hujan Lebat"
    else:
        return "Hujan Sangat Lebat"

def calculate_flood_risk(rainfall_mm):
    """
    Hitung risiko banjir berdasarkan prediksi curah hujan
    
    Args:
        rainfall_mm: curah hujan dalam mm
    
    Returns:
        tuple: (risk_level, risk_color, risk_emoji)
    """
    if rainfall_mm < 20:
        return "Rendah", "green", "🟢"
    elif rainfall_mm < 50:
        return "Sedang", "yellow", "🟡"
    elif rainfall_mm < 100:
        return "Tinggi", "orange", "🟠"
    else:
        return "Sangat Tinggi", "red", "🔴"

def prepare_input_features(input_dict, feature_names):
    """
    Prepare input features untuk prediksi
    
    Args:
        input_dict: dictionary berisi input user
        feature_names: list nama fitur yang dibutuhkan model
    
    Returns:
        pd.DataFrame: dataframe siap untuk prediksi
    """
    # Buat dataframe dari input
    df = pd.DataFrame([input_dict])
    
    # Tambahkan fitur yang missing dengan nilai 0
    for feat in feature_names:
        if feat not in df.columns:
            df[feat] = 0.0
    
    # Reorder sesuai feature_names
    df = df[feature_names]
    
    return df

def format_date_range(start_date, end_date):
    """
    Format date range untuk display
    
    Args:
        start_date: tanggal mulai
        end_date: tanggal akhir
    
    Returns:
        str: formatted date range
    """
    return f"{start_date.strftime('%d %B %Y')} - {end_date.strftime('%d %B %Y')}"

def calculate_statistics(data_series):
    """
    Hitung statistik deskriptif
    
    Args:
        data_series: pandas Series
    
    Returns:
        dict: statistik deskriptif
    """
    return {
        'count': int(len(data_series)),
        'mean': float(data_series.mean()),
        'median': float(data_series.median()),
        'std': float(data_series.std()),
        'min': float(data_series.min()),
        'max': float(data_series.max()),
        'sum': float(data_series.sum())
    }

def filter_by_date_range(df, start_date, end_date):
    """
    Filter dataframe by date range
    
    Args:
        df: dataframe dengan DatetimeIndex
        start_date: tanggal mulai
        end_date: tanggal akhir
    
    Returns:
        pd.DataFrame: filtered dataframe
    """
    mask = (df.index >= pd.to_datetime(start_date)) & (df.index <= pd.to_datetime(end_date))
    return df[mask]

def get_month_name(month_num):
    """
    Konversi nomor bulan ke nama bulan (Indonesia)
    
    Args:
        month_num: nomor bulan (1-12)
    
    Returns:
        str: nama bulan
    """
    month_names = {
        1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
        5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
        9: "September", 10: "Oktober", 11: "November", 12: "Desember"
    }
    return month_names.get(month_num, "Unknown")

def create_lag_features(series, lags):
    """
    Create lag features dari time series
    
    Args:
        series: pandas Series
        lags: list of lag periods
    
    Returns:
        pd.DataFrame: dataframe dengan lag features
    """
    df = pd.DataFrame()
    for lag in lags:
        df[f'lag_{lag}'] = series.shift(lag)
    return df

def create_rolling_features(series, windows):
    """
    Create rolling window features
    
    Args:
        series: pandas Series
        windows: list of window sizes
    
    Returns:
        pd.DataFrame: dataframe dengan rolling features
    """
    df = pd.DataFrame()
    for window in windows:
        df[f'roll_mean_{window}'] = series.rolling(window=window, min_periods=1).mean()
        df[f'roll_std_{window}'] = series.rolling(window=window, min_periods=1).std()
    return df

def validate_input_range(value, min_val, max_val, var_name):
    """
    Validasi input berada dalam range yang valid
    
    Args:
        value: nilai input
        min_val: nilai minimum
        max_val: nilai maksimum
        var_name: nama variabel
    
    Returns:
        tuple: (is_valid, message)
    """
    if value < min_val or value > max_val:
        return False, f"{var_name} harus antara {min_val} dan {max_val}"
    return True, "Valid"

def export_to_csv(df, filename):
    """
    Export dataframe to CSV
    
    Args:
        df: pandas DataFrame
        filename: nama file
    
    Returns:
        str: CSV string
    """
    return df.to_csv(index=True)

def format_metric_value(value, metric_type):
    """
    Format nilai metrik untuk display
    
    Args:
        value: nilai metrik
        metric_type: jenis metrik (rmse, mae, r2, mape)
    
    Returns:
        str: formatted value
    """
    if metric_type in ['rmse', 'mae']:
        return f"{value:.4f}"
    elif metric_type == 'r2':
        return f"{value:.4f}"
    elif metric_type == 'mape':
        return f"{value:.2f}%"
    else:
        return f"{value:.2f}"
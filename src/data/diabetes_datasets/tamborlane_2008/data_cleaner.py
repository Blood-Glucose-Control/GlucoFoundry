"""
Data cleaning module for Tamborlane 2008 CGM dataset.

This module provides functions to clean and preprocess CGM data from the Tamborlane 2008 study.
The data format includes columns like RecID, PtID, DeviceDate, DeviceTime, GlucoseValue, etc.
"""

import logging
from typing import Any, Dict, Tuple

import pandas as pd

from ....utils.unit import mg_dl_to_mmol_l, mmol_l_to_mg_dl
from ...utils.patient_id import format_patient_id

logger = logging.getLogger(__name__)

BG_MIN_MGDL = 20
BG_MAX_MGDL = 600


def clean_tamborlane_2008_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and transform data from the Tamborlane 2008 dataset.

    This function processes the dataset by:
    1. Standardizing column names
    2. Converting glucose units if necessary
    3. Handling missing values
    4. Creating datetime columns
    5. Removing outliers and invalid measurements

    Args:
        df: Raw dataframe containing Tamborlane 2008 CGM data

    Returns:
        A cleaned DataFrame with standardized columns and processed measurements.
    """
    logger.info("Starting Tamborlane 2008 data cleaning process...")

    # Create a copy to avoid modifying the original
    data = df.copy()

    # Standardize column names based on the actual CGM format
    column_mapping = {
        # Map from actual column names to standardized names
        "RecID": "record_id",
        "PtID": "patient_id",
        "DeviceDate": "device_date",
        "DeviceTime": "device_time",
        "GlucoseValue": "bg_mg_dl",
        "GlucoseDisplayTime": "display_time",
        # Legacy mappings for compatibility
        "Subject ID": "patient_id",
        "Subject_ID": "patient_id",
        "patient_id": "patient_id",
        "Patient_ID": "patient_id",
        "Time": "datetime",
        "timestamp": "datetime",
        "Timestamp": "datetime",
        "Date": "date",
        "Glucose": "bg_mg_dl",
        "glucose": "bg_mg_dl",
        "CGM": "bg_mg_dl",
        "cgm": "bg_mg_dl",
        "BG": "bg_mg_dl",
        "bg": "bg_mg_dl",
    }

    # Coalesce aliases before renaming to avoid duplicate columns after concat.
    # Parse first so an unparseable preferred value doesn't mask a valid alias.
    alias_parsers = {
        "datetime": lambda s: pd.to_datetime(s, format="mixed", errors="coerce"),
        "bg_mg_dl": lambda s: pd.to_numeric(s, errors="coerce"),
    }
    for source, target in column_mapping.items():
        if source == target or source not in data.columns:
            continue
        if target in data.columns:
            parse = alias_parsers.get(target, lambda s: s)
            data[target] = parse(data[target]).fillna(parse(data[source]))
            data.drop(columns=source, inplace=True)
        else:
            data.rename(columns={source: target}, inplace=True)

    # Prefer the source-specific timestamp, then fill missing rows from other
    # supported timestamp formats in case concatenated files have mixed schemas.
    datetime_candidates = []
    if "DeviceDtTm" in data.columns:
        datetime_candidates.append(
            pd.to_datetime(data["DeviceDtTm"], format="mixed", errors="coerce")
        )
    if "datetime" in data.columns:
        datetime_candidates.append(
            pd.to_datetime(data["datetime"], format="mixed", errors="coerce")
        )
    if "device_date" in data.columns and "device_time" in data.columns:
        datetime_str = (
            data["device_date"]
            .astype("string")
            .str.cat(data["device_time"].astype("string"), sep=" ")
        )
        datetime_candidates.append(
            pd.to_datetime(datetime_str, format="mixed", errors="coerce")
        )
    if "display_time" in data.columns:
        datetime_candidates.append(
            pd.to_datetime(data["display_time"], format="mixed", errors="coerce")
        )
    if "date" in data.columns and "time" in data.columns:
        datetime_str = (
            data["date"]
            .astype("string")
            .str.cat(data["time"].astype("string"), sep=" ")
        )
        datetime_candidates.append(
            pd.to_datetime(datetime_str, format="mixed", errors="coerce")
        )
    if datetime_candidates:
        parsed_datetime = datetime_candidates[0]
        for candidate in datetime_candidates[1:]:
            parsed_datetime = parsed_datetime.fillna(candidate)
        data["datetime"] = parsed_datetime
        logger.info("Created datetime column from available timestamp sources")

    # Ensure patient ID column exists and apply standardized format: tam_###
    if "patient_id" in data.columns:
        data["patient_id"] = data["patient_id"].apply(
            lambda x: format_patient_id("tamborlane_2008", x)
        )
    else:
        logger.warning("No patient ID column found, will assign generic ID")
        data["patient_id"] = "tam_1"

    # Native mmol/L readings take precedence; fill only the missing rows from
    # mg/dL so concatenated files with mixed units keep every reading.
    if "bg_mg_dl" in data.columns:
        data["bg_mg_dl"] = pd.to_numeric(data["bg_mg_dl"], errors="coerce")
        converted = mg_dl_to_mmol_l(data["bg_mg_dl"])
        if "bg_mM" in data.columns:
            native = pd.Series(pd.to_numeric(data["bg_mM"], errors="coerce"))
            data["bg_mM"] = native.fillna(converted)
        else:
            data["bg_mM"] = converted
        logger.info("Converted missing glucose values from mg/dL to mmol/L")

    # Handle missing values
    # Remove rows where glucose is NaN or 0 (invalid readings)
    initial_rows = len(data)
    if "bg_mM" in data.columns:
        data = data[data["bg_mM"].notna() & (data["bg_mM"] > 0)]
    elif "bg_mg_dl" in data.columns:
        data = data[data["bg_mg_dl"].notna() & (data["bg_mg_dl"] > 0)]
    removed_rows = initial_rows - len(data)
    if removed_rows > 0:
        logger.info(f"Removed {removed_rows} rows with invalid glucose readings")

    # Remove outliers outside the 20-600 mg/dL sensor range. Bounds are defined
    # in mg/dL and converted exactly so a 600 mg/dL reading is not dropped by a
    # rounded mmol/L literal.
    outliers_before = len(data)
    if "bg_mM" in data.columns:
        low, high = mg_dl_to_mmol_l(BG_MIN_MGDL), mg_dl_to_mmol_l(BG_MAX_MGDL)
        data = data[(data["bg_mM"] >= low) & (data["bg_mM"] <= high)]
    elif "bg_mg_dl" in data.columns:
        data = data[
            (data["bg_mg_dl"] >= BG_MIN_MGDL) & (data["bg_mg_dl"] <= BG_MAX_MGDL)
        ]
    outliers_removed = outliers_before - len(data)
    if outliers_removed > 0:
        logger.info(f"Removed {outliers_removed} outlier glucose readings")

    # Remove invalid datetime entries
    if "datetime" in data.columns:
        invalid_dt = data["datetime"].isna().sum()
        if invalid_dt > 0:
            logger.warning(f"Found {invalid_dt} rows with invalid datetime values")
            data = data[data["datetime"].notna()]

    # Add additional columns that might be useful
    # Message type for compatibility with other datasets
    data["msg_type"] = "cgm"  # All readings are CGM in this dataset

    # Sort by patient and time
    if "patient_id" in data.columns and "datetime" in data.columns:
        data = data.sort_values(["patient_id", "datetime"])

    logger.info(f"Cleaning complete. Final dataset has {len(data)} rows")

    return data


def clean_dataset_data(df: pd.DataFrame) -> pd.DataFrame:
    """Canonical cleaner helper name for Tamborlane 2008 raw inputs."""
    return clean_tamborlane_2008_data(df)


def process_single_patient_tamborlane(
    patient_data_tuple: Tuple, store_intermediate_data: bool = False
) -> Tuple[str, pd.DataFrame]:
    """
    Process a single patient's data including datetime creation and preprocessing.

    Args:
        patient_data_tuple: Tuple containing (patient_id, data, generic_patient_start_date)
        store_intermediate_data: Whether to save intermediate data to cache

    Returns:
        Tuple containing (patient_id, processed_data)
    """
    patient_id, data, generic_patient_start_date = patient_data_tuple
    logger.info(f"Processing Tamborlane patient {patient_id} data...")

    # Create a copy to avoid modifying the original
    data_copy = data.copy()

    # Handle datetime column
    if "datetime" in data_copy.columns:
        # If datetime is already a proper datetime column
        if not pd.api.types.is_datetime64_any_dtype(data_copy["datetime"]):
            data_copy["datetime"] = pd.to_datetime(
                data_copy["datetime"], errors="coerce"
            )
    else:
        # Create datetime column if it doesn't exist
        logger.warning(
            f"No datetime column found for patient {patient_id}, creating from index or row number"
        )
        # Assuming 5-minute intervals for CGM data if no time info available
        data_copy["datetime"] = pd.date_range(
            start=generic_patient_start_date, periods=len(data_copy), freq="5min"
        )

    # Set datetime as index. Drop the column so "datetime" is only an index
    # level and not also a column -- otherwise the downstream merge_asof on
    # "datetime" in ensure_regular_time_intervals() raises "'datetime' is both an
    # index level and a column label, which is ambiguous" (matches every other
    # dataset cleaner, which all set_index("datetime", drop=True)).
    if "datetime" in data_copy.columns:
        data_copy = data_copy.set_index("datetime", drop=True)

    # Store intermediate data if requested
    if store_intermediate_data:
        from ...cache_manager import get_cache_manager

        cache_manager = get_cache_manager()
        dir_path = (
            cache_manager.get_absolute_path_by_type("tamborlane_2008", "cleaning_step")
            / "datetime_index"
        )
        dir_path.mkdir(parents=True, exist_ok=True)
        data_copy.to_csv(dir_path / f"{patient_id}.csv", index=True)

    # Run preprocessing pipeline if available
    try:
        from ...preprocessing.pipeline import preprocessing_pipeline

        # Device clocks drift in phase, so bin readings to the 5-minute grid and
        # average rather than keeping one reading per slot (which drops readings).
        # Aggregation sums non-glucose numeric columns: keep the first record ID
        # and derive mg/dL from the averaged mmol/L value.
        if "record_id" in data_copy.columns:
            data_copy["record_id"] = data_copy["record_id"].astype("string")
        processed_data = preprocessing_pipeline(
            patient_id, data_copy, use_aggregation=True, freq_mins=5
        )
        if "bg_mg_dl" in processed_data.columns:
            processed_data["bg_mg_dl"] = mmol_l_to_mg_dl(processed_data["bg_mM"])
    except ImportError:
        logger.warning("Preprocessing pipeline not available, returning data as-is")
        processed_data = data_copy

    return patient_id, processed_data


def process_single_patient_data(
    patient_data_tuple: Tuple, store_intermediate_data: bool = False
) -> Tuple[str, pd.DataFrame]:
    """Canonical single-patient preprocessing helper name."""
    return process_single_patient_tamborlane(
        patient_data_tuple,
        store_intermediate_data=store_intermediate_data,
    )


def extract_cgm_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract CGM-specific features from the glucose data.

    Args:
        df: DataFrame with glucose measurements

    Returns:
        DataFrame with additional CGM features
    """
    df = df.copy()

    # Calculate rate of change if we have regular time intervals
    if "bg_mM" in df.columns:
        # Calculate glucose rate of change (mmol/L per 5 minutes)
        df["glucose_roc"] = df["bg_mM"].diff()

        # Calculate rolling statistics (window-based features)
        # Using time-based windows for robustness
        if isinstance(df.index, pd.DatetimeIndex):
            df["glucose_1h_mean"] = df["bg_mM"].rolling("1h", center=True).mean()
            df["glucose_1h_std"] = df["bg_mM"].rolling("1h", center=True).std()
            df["glucose_3h_mean"] = df["bg_mM"].rolling("3h", center=True).mean()
            df["glucose_3h_std"] = df["bg_mM"].rolling("3h", center=True).std()
        else:
            # Fall back to fixed window sizes (12 periods = 1 hour at 5-min intervals)
            df["glucose_1h_mean"] = df["bg_mM"].rolling(12, center=True).mean()
            df["glucose_1h_std"] = df["bg_mM"].rolling(12, center=True).std()
            df["glucose_3h_mean"] = df["bg_mM"].rolling(36, center=True).mean()
            df["glucose_3h_std"] = df["bg_mM"].rolling(36, center=True).std()

        # Missing glucose bins are unobserved, not out-of-range readings.
        observed = df["bg_mM"].notna()
        flags = {
            "in_range": (df["bg_mM"] >= 3.9) & (df["bg_mM"] <= 10.0),
            "below_range": df["bg_mM"] < 3.9,
            "above_range": df["bg_mM"] > 10.0,
            # Non-overlapping consensus levels: mild + severe == below/above.
            "hypo_mild": (df["bg_mM"] >= 3.0) & (df["bg_mM"] < 3.9),
            "hypo_severe": df["bg_mM"] < 3.0,
            "hyper_mild": (df["bg_mM"] > 10.0) & (df["bg_mM"] <= 13.9),
            "hyper_severe": df["bg_mM"] > 13.9,
        }
        for column, flag in flags.items():
            df[column] = flag.astype("Int8").where(observed)

        # Glucose variability metrics
        df["glucose_cv"] = (
            df["glucose_1h_std"] / df["glucose_1h_mean"]
        )  # Coefficient of variation

        # Time-based features if datetime index
        if isinstance(df.index, pd.DatetimeIndex):
            df["hour"] = df.index.hour
            df["day_of_week"] = df.index.dayofweek
            df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

            # Time of day categories
            df["time_of_day"] = pd.cut(
                df["hour"],
                bins=[0, 6, 12, 18, 24],
                labels=["night", "morning", "afternoon", "evening"],
                include_lowest=True,
            )

    return df


def validate_tamborlane_data(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate the cleaned Tamborlane dataset and return quality metrics.

    Args:
        df: Cleaned DataFrame

    Returns:
        Dictionary containing validation metrics
    """
    metrics = {}

    # Basic statistics
    metrics["total_rows"] = len(df)
    metrics["unique_patients"] = (
        df["patient_id"].nunique() if "patient_id" in df.columns else 0
    )

    # Data completeness
    if "bg_mM" in df.columns:
        metrics["missing_glucose"] = df["bg_mM"].isna().sum()
    elif "bg_mg_dl" in df.columns:
        metrics["missing_glucose"] = df["bg_mg_dl"].isna().sum()
    else:
        metrics["missing_glucose"] = 0

    metrics["missing_datetime"] = (
        int(pd.Series(df.index.isna(), dtype="bool").to_numpy().sum())
        if isinstance(df.index, pd.DatetimeIndex)
        else 0
    )

    # Glucose statistics
    if "bg_mM" in df.columns:
        metrics["glucose_mean"] = df["bg_mM"].mean()
        metrics["glucose_std"] = df["bg_mM"].std()
        metrics["glucose_min"] = df["bg_mM"].min()
        metrics["glucose_max"] = df["bg_mM"].max()

        # Time in range metrics
        if "in_range" in df.columns:
            metrics["time_in_range"] = df["in_range"].mean() * 100
            metrics["time_below_range"] = df["below_range"].mean() * 100
            metrics["time_above_range"] = df["above_range"].mean() * 100
    elif "bg_mg_dl" in df.columns:
        metrics["glucose_mean_mg_dl"] = df["bg_mg_dl"].mean()
        metrics["glucose_std_mg_dl"] = df["bg_mg_dl"].std()
        metrics["glucose_min_mg_dl"] = df["bg_mg_dl"].min()
        metrics["glucose_max_mg_dl"] = df["bg_mg_dl"].max()

    # Data frequency
    if isinstance(df.index, pd.DatetimeIndex) and len(df) > 1:
        time_diffs = df.index.to_series().diff()
        metrics["median_interval_minutes"] = time_diffs.median().total_seconds() / 60
        metrics["mean_interval_minutes"] = time_diffs.mean().total_seconds() / 60

    # Per-patient statistics
    if "patient_id" in df.columns and (
        "bg_mM" in df.columns or "bg_mg_dl" in df.columns
    ):
        glucose_col = "bg_mM" if "bg_mM" in df.columns else "bg_mg_dl"
        patient_stats = df.groupby("patient_id").agg(
            {glucose_col: ["count", "mean", "std"]}
        )
        metrics["mean_readings_per_patient"] = patient_stats[
            (glucose_col, "count")
        ].mean()
        metrics["std_readings_per_patient"] = patient_stats[
            (glucose_col, "count")
        ].std()
        metrics["min_readings_per_patient"] = patient_stats[
            (glucose_col, "count")
        ].min()
        metrics["max_readings_per_patient"] = patient_stats[
            (glucose_col, "count")
        ].max()

    return metrics


def prepare_for_modeling(
    df: pd.DataFrame, lookback_hours: int = 4, prediction_horizon_hours: int = 1
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prepare the data for machine learning modeling with lookback features.

    Args:
        df: Cleaned DataFrame with glucose measurements
        lookback_hours: Number of hours to look back for features
        prediction_horizon_hours: Number of hours ahead to predict

    Returns:
        Tuple of (features_df, target_df)
    """
    df = df.copy()

    # Ensure we have datetime index
    if not isinstance(df.index, pd.DatetimeIndex):
        if "datetime" in df.columns:
            df = df.set_index("datetime")
        else:
            raise ValueError("DataFrame must have DatetimeIndex or datetime column")

    # Determine glucose column
    glucose_col = "bg_mM" if "bg_mM" in df.columns else "bg_mg_dl"

    # Create lagged features
    lookback_periods = int(lookback_hours * 12)  # Assuming 5-minute intervals
    for i in range(1, lookback_periods + 1):
        df[f"bg_lag_{i * 5}min"] = df[glucose_col].shift(i)

    # Create target (future glucose value)
    prediction_periods = int(prediction_horizon_hours * 12)
    df["target"] = df[glucose_col].shift(-prediction_periods)

    # Add additional engineered features
    if "glucose_roc" in df.columns:
        # Include rate of change features
        for i in range(1, min(6, lookback_periods)):
            df[f"roc_lag_{i * 5}min"] = df["glucose_roc"].shift(i)

    # Remove rows with NaN values from lagging
    df = df.dropna()

    # Separate features and target
    feature_cols = [
        col for col in df.columns if col.startswith(("bg_lag_", "roc_lag_", "glucose_"))
    ]

    # Add time-based features if available
    if "hour" in df.columns:
        feature_cols.extend(["hour", "day_of_week", "is_weekend"])

    features_df = df[feature_cols]
    target_df = df[["target"]]

    return features_df, target_df

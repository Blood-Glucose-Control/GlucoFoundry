# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Empatica E4 wristband signals of the BIG IDEAs dataset, on the 5-minute grid.

The wristband files are large, so the loader reads a signal only when asked to
(``BigIdeasDataLoader(heart_rate=True, accelerometer=True)``). Each signal is one
CSV per participant ``NNN`` with a time on every row:

- ``NNN/HR_NNN.csv``: heart rate (beats per minute), one row per second. The
  header is ``datetime, hr``. Participant 001's times are ``M/D/YY H:MM``, cut
  to the minute; the others are ``YYYY-MM-DD HH:MM:SS``.
- ``NNN/ACC_NNN.csv``: acceleration on three axes in 1/64 g, 32 rows per second.
  The header is ``datetime, acc_x, acc_y, acc_z``. Times are
  ``YYYY-MM-DD HH:MM:SS.ffffff`` for every participant.

A signal is reduced to one value per 5-minute mark and stored under
``interim/<REDUCED_DIRNAME>/``. The raw file is read (and downloaded) only when
that reduced file is missing, so it is needed once.
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from ...download_checksums import BIG_IDEAS_WRISTBAND_SHA256
from ...downloads import download_missing_files
from ...models import ColumnNames, RemoteFile

logger = logging.getLogger(__name__)

INTERVAL = "5min"
PHYSIONET_FILES_URL = "https://physionet.org/files/big-ideas-glycemic-wearable/1.1.3"
#: Folder under ``interim/`` holding the reduced signals. The name changes when
#: a reduction changes, so files reduced by an older rule are not read.
REDUCED_DIRNAME = "wristband_5min_v1"

_MINUTE_STAMP_FORMAT = "%m/%d/%y %H:%M"
_SECOND_STAMP_FORMAT = "%Y-%m-%d %H:%M:%S"
_MICROSECOND_STAMP_FORMAT = "%Y-%m-%d %H:%M:%S.%f"

#: Accelerometer samples per second, and units per g (the range is -2 g to 2 g).
ACC_SAMPLES_PER_SECOND = 32
ACC_UNITS_PER_G = 64
#: Epoch of the mean amplitude deviation, as Bakrania et al. 2016 use at the wrist.
MAD_EPOCH_SECONDS = 5


def read_heart_rate_csv(path: Path) -> pd.Series:
    """Heart rate samples (beats per minute) indexed by time."""
    df = pd.read_csv(path, encoding="utf-8-sig", skipinitialspace=True, dtype=str)
    stamps = df["datetime"]
    stamp_format = (
        _MINUTE_STAMP_FORMAT if "/" in stamps.iloc[0] else _SECOND_STAMP_FORMAT
    )
    return pd.Series(
        np.asarray(pd.to_numeric(df["hr"]), dtype=float),
        index=pd.DatetimeIndex(pd.to_datetime(stamps, format=stamp_format)),
    )


def nearest_marks(times: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The 5-minute mark nearest to each time: from 2.5 minutes before the mark
    to just under 2.5 minutes after it. A time exactly halfway goes to the later
    mark (``round`` would send it to the earlier one every other time)."""
    return (times + pd.Timedelta(INTERVAL) / 2).floor(INTERVAL)


def reduce_heart_rate(samples: pd.Series) -> pd.Series:
    """Mean heart rate of the samples nearest to each 5-minute mark.

    A mark with no samples is left out. The mean is how the shared resampling
    combines ``hr_bpm`` (``MEAN_COLUMNS`` in ``preprocessing/sampling.py``).
    """
    marks = nearest_marks(pd.DatetimeIndex(samples.index))
    return pd.Series(samples.groupby(marks).mean())


def read_accelerometer_csv(path: Path) -> pd.DataFrame:
    """Accelerometer samples (``acc_x``, ``acc_y``, ``acc_z`` in 1/64 g) by time."""
    # A file has up to 23 million rows; the pyarrow engine reads one in seconds.
    df = pd.read_csv(path, engine="pyarrow")
    df.columns = df.columns.str.strip()
    stamps = pd.to_datetime(df.pop("datetime"), format=_MICROSECOND_STAMP_FORMAT)
    samples = df[["acc_x", "acc_y", "acc_z"]].astype("float32")
    if samples.isna().to_numpy().any() or stamps.isna().any():
        raise ValueError(f"{path} has rows without a time or an acceleration")
    return samples.set_index(pd.DatetimeIndex(stamps))


def mean_amplitude_deviation(samples: pd.DataFrame) -> pd.Series:
    """Mean amplitude deviation (MAD) of each 5-second epoch, in milli-g.

    The mean absolute difference between the size of the acceleration vector
    and its mean over the epoch: ``MAD = mean(|r - mean(r)|)`` with
    ``r = sqrt(x^2 + y^2 + z^2)`` (Vähä-Ypyä et al. 2015, PLoS ONE 10(8):
    e0134813). Subtracting the epoch's mean removes gravity, so a wristband at
    rest gives 0 in any position.

    Args:
        samples: Accelerometer samples in 1/64 g, indexed by time.

    Returns:
        MAD by the start of the epoch. An epoch that lacks samples, at the
        start or end of a session, is left out.
    """
    size = np.sqrt(np.square(samples.to_numpy(dtype=float)).sum(axis=1))
    epoch_starts = samples.index.to_series().dt.floor(f"{MAD_EPOCH_SECONDS}s")
    epoch_of_sample, epochs = pd.factorize(epoch_starts.to_numpy())
    count = np.bincount(epoch_of_sample)
    mean_size = np.bincount(epoch_of_sample, weights=size) / count
    deviation = np.abs(size - mean_size[epoch_of_sample])
    mad = np.bincount(epoch_of_sample, weights=deviation) / count
    complete = count == MAD_EPOCH_SECONDS * ACC_SAMPLES_PER_SECOND
    return pd.Series(
        1000 / ACC_UNITS_PER_G * mad[complete], index=pd.DatetimeIndex(epochs[complete])
    )


def reduce_accelerometer(samples: pd.DataFrame) -> pd.Series:
    """Mean of the MAD of the epochs nearest to each 5-minute mark, in milli-g.

    60 epochs make up a mark. A mark with no complete epoch is left out.
    """
    mad = mean_amplitude_deviation(samples)
    return pd.Series(mad.groupby(nearest_marks(pd.DatetimeIndex(mad.index))).mean())


@dataclass(frozen=True)
class WristbandSignal:
    """One wristband signal: its source file and how it becomes a column."""

    #: Output column.
    column: str
    #: The source file of participant ``NNN`` is ``NNN/<file_prefix>_NNN.csv``.
    file_prefix: str
    #: Reads a source file and returns one value per 5-minute mark.
    reduce_file: Callable[[Path], pd.Series]

    def source_path(self, participant: int) -> str:
        """POSIX path of a participant's source file under ``raw/``."""
        return f"{participant:03d}/{self.file_prefix}_{participant:03d}.csv"

    def remote_file(self, participant: int) -> RemoteFile:
        """Where to download a participant's source file, with its SHA-256."""
        path = self.source_path(participant)
        return RemoteFile(
            url=f"{PHYSIONET_FILES_URL}/{path}",
            sha256=BIG_IDEAS_WRISTBAND_SHA256[path],
            path=path,
        )

    def reduced_path(self, interim_path: Path, participant: int) -> Path:
        """Path of a participant's reduced signal under ``interim/``."""
        name = f"{self.file_prefix}_{participant:03d}.parquet"
        return interim_path / REDUCED_DIRNAME / name


HEART_RATE = WristbandSignal(
    column=ColumnNames.HR_BPM.value,
    file_prefix="HR",
    reduce_file=lambda path: reduce_heart_rate(read_heart_rate_csv(path)),
)
ACCELEROMETER = WristbandSignal(
    column=ColumnNames.ACTIVITY.value,
    file_prefix="ACC",
    reduce_file=lambda path: reduce_accelerometer(read_accelerometer_csv(path)),
)


def _write_reduced(series: pd.Series, path: Path, column: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = series.rename(column).rename_axis(ColumnNames.DATETIME.value).to_frame()
    # Written under another name first, so a file that exists is complete.
    partial = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        frame.to_parquet(partial)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def load_reduced_signal(
    signal: WristbandSignal, participant: int, raw_path: Path, interim_path: Path
) -> pd.Series:
    """One participant's signal on 5-minute marks.

    Reads the reduced file if there is one. Otherwise downloads the source file
    if it is missing, reduces it and stores the result.

    Raises:
        RuntimeError: If the source file is needed and can't be downloaded.
    """
    reduced_path = signal.reduced_path(interim_path, participant)
    if not reduced_path.is_file():
        download_missing_files([signal.remote_file(participant)], raw_path)
        source = raw_path / signal.source_path(participant)
        logger.info("Reducing %s to the 5-minute grid", source)
        _write_reduced(signal.reduce_file(source), reduced_path, signal.column)
    # Always read the stored file, so the first load and later ones are the same
    return pd.Series(pd.read_parquet(reduced_path)[signal.column])


def load_wristband(
    signals: Sequence[WristbandSignal],
    participant: int,
    raw_path: Path,
    interim_path: Path,
) -> pd.DataFrame:
    """One participant's ``signals``: a column for each, on 5-minute marks.

    A mark is present if any signal has a value on it.
    """
    return pd.DataFrame(
        {
            signal.column: load_reduced_signal(
                signal, participant, raw_path, interim_path
            )
            for signal in signals
        }
    )

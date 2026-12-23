# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

from enum import Enum
from pathlib import Path, PurePosixPath, PureWindowsPath

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DatasetSourceType(str, Enum):
    """Fetch strategy for a dataset's raw data (not the dataset identity)."""

    HUGGING_FACE = "hugging_face"
    LOCAL = "local"
    MANUAL = "manual"
    URL = "url"  # Downloaded from the original host (DatasetConfig.downloads)


# preprocessing/sampling.py decides how each column is combined when resampling:
# add a new measured rate to MEAN_COLUMNS, an event quantity to SUM_COLUMNS and a
# basal-schedule column to LAST_COLUMNS. Anything else keeps its first value.
class ColumnNames(str, Enum):
    BG = "bg_mM"
    DATETIME = "datetime"  # This shoud be INDEX
    P_NUM = "patient_id"
    DOSE_UNITS = "dose_units"
    BOLUS = "bolus"
    EXTENDED_BOLUS = "extendedBolus"  # Insulin delivered over time (U), Aleppo
    CARBOHYDRATE_G = "carbohydrate_g"
    FOOD_G = "carbohydrate_g"  # Legacy alias; prefer CARBOHYDRATE_G
    MSG_TYPE = "msg_type"
    COB = "cob"
    CARB_AVAILABILITY = "carb_availability"
    IOB = "iob"
    INSULIN_AVAILABILITY = "insulin_availability"
    # Time features
    HOUR_SIN = "hour_sin"
    HOUR_COS = "hour_cos"
    CALS = "calories"
    STEPS = "step_count"
    HR_BPM = "hr_bpm"
    ACTIVITY = "activity"
    RECORD_TYPE = (
        "record_type"  # Extra info for the record type (CGM, CALIBRATION, etc.)
    )
    RATE = "rate"  # Basal rate units/hr
    BASAL_DURATION_MINS = "basal_duration_mins"  # Basal duration in minutes
    SUPR_BASAL_TYPE = "supr_basal_type"  # Supr basal type
    SUPR_RATE = "supr_rate"  # Supr basal rate


class RemoteFile(BaseModel):
    """One raw file (or zip archive) to download from the dataset's own host."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str = Field(pattern=r"^https://")
    # SHA-256 of the downloaded bytes (of the zip itself for an archive).
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    # POSIX path under raw/. For an archive: the file or folder inside the zip
    # to keep, which ends up at the same path under raw/.
    path: str
    archive: bool = False

    @field_validator("path")
    @classmethod
    def _path_stays_inside_raw(cls, value: str) -> str:
        path = PurePosixPath(value)
        if (
            not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or "\\" in value
            or PureWindowsPath(value).drive
        ):
            raise ValueError("path must be a relative POSIX path inside raw/")
        return path.as_posix()

    def is_in(self, raw_path: Path) -> bool:
        """Whether the download is in place: a file, or a file or folder of a zip."""
        target = raw_path / self.path
        return target.exists() if self.archive else target.is_file()


class DatasetConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid",  # No extra fields allowed
        validate_assignment=True,  # Validate on assignment
        frozen=True,  # Immutable
    )

    source: DatasetSourceType  # Source type of the dataset
    cache_path: str | None = (
        None  # Cache path relative to the cache root (should include raw and processed directories)
    )
    required_files: list[str] = Field(
        default_factory=list
    )  # Optional raw data files of the dataset (empty list if no files required)
    downloads: list[RemoteFile] = Field(
        default_factory=list
    )  # Files to fetch for a URL source; each is also a required file

    # Metadata of the dataset
    url: str = Field(pattern=r"^https?://")
    description: str = Field(min_length=1)
    citation: str = Field(min_length=1)
    hf_dataset_id: str | None = None

    @model_validator(mode="after")
    def _downloads_match_source(self) -> "DatasetConfig":
        if (self.source is DatasetSourceType.URL) != bool(self.downloads):
            raise ValueError(
                "downloads must be set for a URL source and only for a URL source"
            )
        paths = [PurePosixPath(file.path) for file in self.downloads]
        for i, path in enumerate(paths):
            for other in paths[i + 1 :]:
                if path.is_relative_to(other) or other.is_relative_to(path):
                    raise ValueError(f"download paths overlap: {path} and {other}")
        return self

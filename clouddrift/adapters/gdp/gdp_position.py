"""
This module provides functions and metadata to convert the Global Drifter Program (GDP)
edited position files ("p-files") to a ragged-array dataset.

The p-files hold the quality-controlled positions of the drifters, one row per position
fix, with the columns (from ``header_buoydata_edited_pfiles.txt``)::

    ID, Position Time (MM, DD.dd, YYYY), Lat, Lon, Quality Index

The rows are kept as the DAC wrote them, including those without a position (``NaN``
latitude and longitude). Only rows that cannot be placed in the dataset, because their
drifter id or their date cannot be read, are removed.

The drifter metadata (WMO number, deployment and end dates, drogue loss date, ...) comes
from the GDP directory files and is shared with the :mod:`clouddrift.adapters.gdp_sensor`
adapter, whose generic helpers this module reuses.
"""

from __future__ import annotations

import datetime
import logging
import os
import tempfile
import warnings
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, as_completed, wait

import numpy as np
import pandas as pd
import xarray as xr
from tqdm.asyncio import tqdm

from clouddrift.adapters.gdp import get_gdp_metadata
from clouddrift.adapters.gdp.gdp_sensor import (
    _COORDS,
    _DATA_URL,
    _FILENAME_TEMPLATE,
    _METADATA_VARS,
    _VAR_DTYPES,
    _VARS_FILL_MAP,
    _apply_remove,
    _apply_transform,
    _parse_datetime_with_day_ratio,
    _rowsize,
    _run_async,
)
from clouddrift.adapters.gdp.gdp_sensor import VARS_ATTRS as _SENSOR_VARS_ATTRS
from clouddrift.adapters.utils import download_with_progress
from clouddrift.ragged import subset
from clouddrift.raggedarray import RaggedArray

_TMP_PATH = os.path.join(tempfile.gettempdir(), "clouddrift", "gdp_position")
_FILE_SUFFIX = "edited_pfiles"

# from header_buoydata_edited_pfiles.txt
# ID,Position Time(MM,DD.dd,YYYY),Lat,Lon,Quality Index
_DATA_VARS = [
    "position_datetime",
    "latitude",
    "longitude",
    "quality_index",
]

_INPUT_COLS = [
    "id",
    "posObsMonth",
    "posObsDay",
    "posObsYear",
    "latitude",
    "longitude",
    "quality_index",
]

_INPUT_COLS_DTYPES = {
    "id": np.int64,
    "posObsMonth": np.int8,
    "posObsDay": np.float64,
    "posObsYear": np.int16,
    "latitude": np.float32,
    "longitude": np.float32,
    "quality_index": np.float32,
}

VARS_ATTRS: dict = {
    # Coordinates and drifter metadata are the same as for the sensor files.
    **{
        name: attrs
        for name, attrs in _SENSOR_VARS_ATTRS.items()
        if name in _COORDS + _METADATA_VARS
    },
    "position_datetime": {
        "long_name": "Position time",
        "comments": "Position datetime derived from the year, month, day and time (represented as a ratio of a day) columns found in the source dataset",
    },
    "latitude": {
        "long_name": "Latitude",
        "units": "degrees_north",
        "comments": "As provided in the source files; NaN where the source files have no position",
    },
    "longitude": {
        "long_name": "Longitude",
        "units": "degrees_east",
        "comments": "As provided in the source files: in the range 0 to 360 degrees east for most drifters, -180 to 180 for some; NaN where the source files have no position",
    },
    "quality_index": {
        "long_name": "Position quality index",
        "units": "-",
        "comments": "Values as provided in the source files: typically 0 to 3 for Argos-based position observations and higher for GPS-based position observations",
    },
}

ATTRS = {
    "title": "Global Drifter Program edited p-files dataset",
    "Conventions": "CF-1.6",
    "date_created": datetime.datetime.now().isoformat(),
    "publisher_name": "GDP Drifter DAC",
    "publisher_email": "aoml.dftr@noaa.gov",
    "publisher_url": "https://www.aoml.noaa.gov/phod/gdp",
    "license": "freely available",
    "processing_level": "edited p-files",
    "metadata_link": "https://www.aoml.noaa.gov/phod/dac/dirall.html",
    "contributor_name": "NOAA Global Drifter Program",
    "contributor_role": "Data Acquisition Center",
    "institution": "NOAA Atlantic Oceanographic and Meteorological Laboratory",
    "summary": "Global Drifter Program position data",
}

_logger = logging.getLogger(__name__)


def _get_download_list(tmp_path: str) -> list[tuple[str, str]]:
    batches = [(1, 5000), (5001, 10_000), (10_001, 15_000), (15_001, "current")]

    requests = list()
    for start, end in batches:
        filename = _FILENAME_TEMPLATE.format(start=start, end=end, suffix=_FILE_SUFFIX)
        requests.append((f"{_DATA_URL}/{filename}", os.path.join(tmp_path, filename)))
    return requests


def _preprocess(id_, **kwargs) -> xr.Dataset:
    md_df: pd.DataFrame | None = kwargs.get("md_df")
    data_df: pd.DataFrame | None = kwargs.get("data_df")
    use_fill_values: bool = kwargs.get("use_fill_values", False)

    if md_df is None or data_df is None:
        raise KeyError("Missing `md_df` or `data_df`, pass them into the `from_files` method")

    traj_md_df = md_df[md_df["ID"] == id_]
    traj_data_df = data_df[data_df["id"] == id_]
    rowsize = len(traj_data_df)

    md_variables = {
        "rowsize": np.array([rowsize], dtype=np.int64),
    }

    if use_fill_values and len(traj_md_df) == 0:
        for md_var in _METADATA_VARS:
            if md_var == "rowsize":
                continue

            fill_val = _VARS_FILL_MAP.get(md_var)
            if fill_val is None:
                raise ValueError(f"Fill value missing for metadata variable: `{md_var}`")

            md_variables.update({md_var: np.array([fill_val])})
    else:
        md_variables.update(
            {
                "wmo_number": traj_md_df[["WMO_number"]].values.flatten(),
                "program_number": traj_md_df[["program_number"]].values.flatten(),
                "buoys_type": traj_md_df[["buoys_type"]].values.flatten(),
                "start_date": traj_md_df[["Start_date"]].values.flatten(),
                "start_lat": traj_md_df[["Start_lat"]].values.flatten(),
                "start_lon": traj_md_df[["Start_lon"]].values.flatten(),
                "end_date": traj_md_df[["End_date"]].values.flatten(),
                "end_lat": traj_md_df[["End_lat"]].values.flatten(),
                "end_lon": traj_md_df[["End_lon"]].values.flatten(),
                "drogue_off_date": traj_md_df[["Drogue_off_date"]].values.flatten(),
                "death_code": traj_md_df[["death_code"]].values.flatten(),
            }
        )

    for md_var in _METADATA_VARS:
        var = md_variables.get(md_var)

        if var is None:
            raise ValueError(f"Metadata variable `{md_var}` cannot be found")

        md_variables.update({md_var: var.astype(_VAR_DTYPES.get(md_var))})

    # RaggedArray.allocate takes the string width of the first drifter, so all drifters must
    # share the same width for buoys_type, otherwise longer types (e.g. "SVPBW") get truncated.
    buoys_type_width = kwargs.get("buoys_type_width")
    if buoys_type_width is not None:
        md_variables["buoys_type"] = md_variables["buoys_type"].astype(f"<U{buoys_type_width}")

    variables = {k: (["traj"], md_variables[k]) for k in md_variables}
    data_vars = {var: (["obs"], traj_data_df[[var]].values.flatten()) for var in _DATA_VARS}

    coords = {
        "id": (["traj"], np.array([id_]).astype(np.int64)),
        "obs_index": (
            ["obs"],
            traj_data_df[["obs_index"]].values.flatten().astype(np.int32),
        ),
    }

    variables.update(data_vars)
    return xr.Dataset(variables, coords=coords)


def _process_chunk(
    df_chunk: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    gdp_metadata_df: pd.DataFrame,
    use_fill_values: bool,
) -> dict[int, xr.Dataset]:
    """Process each dataframe chunk. Return a dictionary mapping each drifter to a unique xarray Dataset."""

    preremove_df_chunk = df_chunk.assign(obs_index=np.arange(start_idx, end_idx))

    # Convert every column to numbers first. Malformed tokens become NaN, and the values are
    # cast from these numbers: casting the original values would fail on valid tokens such as
    # "3.0" whenever a malformed token (or a truncated row) in the chunk makes pandas read the
    # column as text or as floats. Rows whose drifter id or date cannot be read are removed
    # below; all other values are kept as written, NaN where missing or unreadable (e.g. the
    # rows without a position).
    for col in _INPUT_COLS:
        preremove_df_chunk[col] = pd.to_numeric(preremove_df_chunk[col], errors="coerce")

    # Calendar date (without the day fraction); invalid dates (e.g. month 13, February 30)
    # become NaT and are filtered out below instead of failing the datetime parsing.
    preremove_df_chunk["posObsDate"] = pd.to_datetime(
        pd.DataFrame(
            {
                "year": preremove_df_chunk["posObsYear"],
                "month": preremove_df_chunk["posObsMonth"],
                "day": np.floor(preremove_df_chunk["posObsDay"]),
            }
        ),
        errors="coerce",
    )

    current_year = datetime.datetime.now().year

    def not_whole_number(values: pd.Series) -> pd.Series:
        return values.isna() | (values % 1 != 0)

    df_chunk = _apply_remove(
        preremove_df_chunk,
        filters=[
            # Filter out drifter ids that are not whole numbers
            lambda df: not_whole_number(df["id"]),
            # Filter out year values that are invalid, in the future, or predating GDP program
            lambda df: (
                not_whole_number(df["posObsYear"])
                | (df["posObsYear"] > current_year)
                | (df["posObsYear"] < 0)
            ),
            # Filter out month values that are not whole numbers between 1 and 12
            lambda df: (
                not_whole_number(df["posObsMonth"])
                | (df["posObsMonth"] < 1)
                | (df["posObsMonth"] > 12)
            ),
            # Filter out day values outside [1, 32): pandas can turn some out-of-range values
            # into a valid date (e.g. day 107), so the range is checked explicitly as well.
            lambda df: df["posObsDay"].isna() | (df["posObsDay"] < 1) | (df["posObsDay"] >= 32),
            # Filter out invalid calendar dates
            lambda df: df["posObsDate"].isna(),
        ],
    )

    if len(df_chunk) > 0:
        df_chunk = df_chunk.drop(["posObsDate"], axis=1)

    drifter_ds_map = dict[int, xr.Dataset]()

    preremove_len = len(preremove_df_chunk)
    postremove_len = len(df_chunk)

    if preremove_len != postremove_len:
        warnings.warn(f"Filters removed {preremove_len - postremove_len} rows from chunk")

    if postremove_len == 0:
        return drifter_ds_map

    df_chunk = df_chunk.astype(_INPUT_COLS_DTYPES)
    df_chunk = _apply_transform(
        df_chunk,
        {
            "position_datetime": (
                ["posObsMonth", "posObsDay", "posObsYear"],
                _parse_datetime_with_day_ratio,
            ),
        },
    )

    # Find and process drifters found and documented in the drifter metadata.
    ids_in_data = np.unique(df_chunk[["id"]].values)
    ids_with_md = np.intersect1d(ids_in_data, gdp_metadata_df[["ID"]].values)

    if len(ids_with_md) < len(ids_in_data):
        warnings.warn(
            "Chunk has drifter ids not found in the metadata table. "
            + ("Using fill values" if use_fill_values else "Ignoring data observations")
            + f" for missing metadata ids: {np.setdiff1d(ids_in_data, ids_with_md)}."
        )

    ids_to_keep = ids_in_data if use_fill_values else ids_with_md
    if len(ids_to_keep) == 0:
        return drifter_ds_map

    buoys_type_width = max(
        [len(_VARS_FILL_MAP["buoys_type"])]
        + gdp_metadata_df["buoys_type"].astype(str).str.len().tolist()
    )

    ra = RaggedArray.from_files(
        indices=ids_to_keep,
        preprocess_func=_preprocess,
        rowsize_func=_rowsize,
        name_coords=_COORDS,
        name_meta=_METADATA_VARS,
        name_data=_DATA_VARS,
        name_dims={"traj": "rows", "obs": "obs"},
        md_df=gdp_metadata_df,
        data_df=df_chunk,
        use_fill_values=use_fill_values,
        buoys_type_width=buoys_type_width,
        tqdm=dict(disable=True),
    )
    ds = ra.to_xarray()

    for id_ in ids_to_keep:
        drifter_ds_map[id_] = subset(ds, dict(id=id_), row_dim_name="traj")
    return drifter_ds_map


def _combine_chunked_drifter_datasets(datasets: list[xr.Dataset]) -> xr.Dataset:
    """Combines several drifter observations found in separate chunks, ordering them
    by the observations row index.
    """
    traj_dataset = xr.concat(
        datasets, dim="obs", coords="minimal", data_vars=_DATA_VARS, compat="override"
    )

    new_rowsize = sum([ds.rowsize.values[0] for ds in datasets])
    traj_dataset["rowsize"] = xr.DataArray(
        np.array([new_rowsize], dtype=np.int64), coords=traj_dataset["rowsize"].coords
    )

    sort_coord = traj_dataset.coords["obs_index"]
    sort_coord_dim = sort_coord.dims[-1]
    sort_key = sort_coord.data.argsort()

    for coord_name in _COORDS:
        coord = traj_dataset.coords[coord_name]
        dim = coord.dims[-1]
        if dim == sort_coord_dim:
            traj_dataset.coords[coord_name] = coord.isel({dim: sort_key})

    for varname in _DATA_VARS:
        var = traj_dataset[varname]
        traj_dataset[varname] = var.isel({var.dims[-1]: sort_key})

    return traj_dataset


async def _parallel_get(
    sources: list[str],
    gdp_metadata_df: pd.DataFrame,
    chunk_size: int,
    use_fill_values: bool,
    max_chunks: int | None,
) -> list[xr.Dataset]:
    """Parallel process dataset in chunks leveraging multiprocessing."""
    max_workers = max(1, (os.cpu_count() or 0) // 2)
    max_pending = 2 * max_workers
    with ProcessPoolExecutor(max_workers=max_workers) as ppe:
        drifter_chunked_datasets: dict[int, list[xr.Dataset]] = defaultdict(list)
        start_idx = 0
        for fp in tqdm(
            sources,
            desc="Loading files",
            unit="file",
            ncols=80,
            total=len(sources),
            position=0,
        ):
            file_chunks = pd.read_csv(
                fp,
                sep=r"\s+",
                header=None,
                names=_INPUT_COLS,
                engine="c",
                compression="gzip",
                chunksize=chunk_size,
            )

            bar = tqdm(
                desc="Processing file chunks",
                unit="chunk",
                ncols=80,
                position=1,
            )

            def collect(done: set[Future]) -> None:
                for ajob in done:
                    if (exc := ajob.exception()) is not None:
                        _logger.warning(f"bad chunk detected, exception: {exc}")
                        raise exc

                    job_drifter_ds_map: dict[int, xr.Dataset] = ajob.result()
                    for id_, drifter_ds in job_drifter_ds_map.items():
                        drifter_chunked_datasets[id_].append(drifter_ds)
                    bar.update()

            # Keep a bounded number of chunks in flight, so that the raw data held in memory
            # is limited by chunk_size rather than by the size of the file.
            pending: set[Future] = set()
            for idx, chunk in enumerate(file_chunks):
                if max_chunks is not None and idx >= max_chunks:
                    break
                pending.add(
                    ppe.submit(
                        _process_chunk,
                        chunk,
                        start_idx,
                        start_idx + len(chunk),
                        gdp_metadata_df,
                        use_fill_values,
                    )
                )
                start_idx += len(chunk)
                if len(pending) >= max_pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    collect(done)

            done, _ = wait(pending)
            collect(done)
            bar.close()

        combine_jobmap = {
            ppe.submit(_combine_chunked_drifter_datasets, datasets): id_
            for id_, datasets in drifter_chunked_datasets.items()
        }

        bar = tqdm(
            desc="merging drifter chunks",
            unit="drifter",
            ncols=80,
            total=len(combine_jobmap),
            position=2,
        )
        drifter_datasets = list[xr.Dataset]()
        for combine_job in as_completed(combine_jobmap.keys()):
            drifter_datasets.append(combine_job.result())
            bar.update()
        bar.close()
        return drifter_datasets


def to_raggedarray(
    tmp_path: str = _TMP_PATH,
    skip_download: bool = False,
    max: int | None = None,
    chunk_size: int = 100_000,
    use_fill_values: bool = True,
    max_chunks: int | None = None,
) -> RaggedArray:
    """
    Convert GDP edited position files (p-files) into a ragged array format and return it as a RaggedArray.

    This function processes the quality-controlled drifter positions of the NOAA GDP (Global
    Drifter Program) source files, organizes them into a ragged array format, and returns the
    resulting dataset. It supports downloading, filtering, and parallel processing of the data.

    Longitudes are kept as provided in the source files: in the range 0 to 360 degrees east for
    most drifters, but -180 to 180 for some (e.g. 14 drifters deployed in 2013 to 2016).
    Rows without a position are kept, with NaN latitude and longitude, so that the dataset
    holds the p-files as written; only rows whose drifter id or date cannot be read are removed.

    Args:
        tmp_path (str): Path to the temporary directory for storing downloaded files.
                        Defaults to `_TMP_PATH`.
        skip_download (bool): If True, skips downloading the data and assumes it is
                              already available in `tmp_path`. Defaults to False.
        max (int | None): Maximum number of files to process for testing purposes.
                          If None, processes all files. Defaults to None.
        chunk_size (int): Number of observations to process in each chunk. Defaults to 100,000.
        use_fill_values (bool): Whether to use fill values for missing metadata. Defaults to True.
        max_chunks (int | None): Maximum number of chunks to process per file. If None,
                                 processes all chunks. Defaults to None.

    Returns:
        RaggedArray: A RaggedArray instance containing the processed GDP drifter positions.
                     The instance includes both observation and trajectory metadata
                     variables, with appropriate attributes added.

    Raises:
        Any exceptions raised during file operations, data processing, or async tasks
        will propagate to the caller.

    Notes:
        - The function performs parallel processing of drifter data using asyncio.
        - The resulting dataset is sorted by the start date of each drifter.
        - Metadata attributes for variables are added based on predefined mappings.
    """

    os.makedirs(tmp_path, exist_ok=True)

    requests = _get_download_list(tmp_path)

    # Filter down for testing purposes.
    if max:
        requests = requests[:max]

    # Download necessary data and metadata files.
    download_with_progress(requests, skip_download=skip_download)

    gdp_metadata_df = get_gdp_metadata(tmp_path, skip_download=skip_download)

    # Run async process to parallelize data processing.
    drifter_datasets = _run_async(
        _parallel_get(
            [dst for (_, dst) in requests],
            gdp_metadata_df,
            chunk_size,
            use_fill_values,
            max_chunks,
        )
    )

    # Sort the drifters by their start date.
    deploy_dates = [ds["start_date"].data[0] for ds in drifter_datasets]
    sorted_drifter_datasets = [drifter_datasets[idx] for idx in np.argsort(deploy_dates)]

    # Concatenate drifter data and metadata variables separately.
    obs_ds = xr.concat(
        [ds.drop_dims("traj") for ds in sorted_drifter_datasets],
        dim="obs",
        data_vars=_DATA_VARS,
    )
    traj_ds = xr.concat(
        [ds.drop_dims("obs") for ds in sorted_drifter_datasets],
        dim="traj",
        data_vars=_METADATA_VARS,
    )

    # Merge the separate datasets.
    agg_ds = xr.merge([obs_ds, traj_ds])

    # Add variable metadata.
    for var_name in _COORDS + _DATA_VARS + _METADATA_VARS:
        if var_name in VARS_ATTRS.keys():
            agg_ds[var_name].attrs = VARS_ATTRS[var_name]

    attrs_variables = {
        var: agg_ds[var].attrs for var in _COORDS + _METADATA_VARS + _DATA_VARS if var in agg_ds
    }

    return RaggedArray(
        coords={var: agg_ds[var].values for var in _COORDS},
        metadata={var: agg_ds[var].values for var in _METADATA_VARS},
        data={var: agg_ds[var].values for var in _DATA_VARS},
        attrs_global=ATTRS,
        attrs_variables=attrs_variables,
        name_dims={"traj": "rows", "obs": "obs"},
        coord_dims={"id": "traj", "obs_index": "obs"},
        var_dims={
            **{var: ["traj"] for var in _METADATA_VARS},
            **{var: ["obs"] for var in _DATA_VARS},
        },
    )

"""
1. Load official station metadata online (GHCNh by default, or legacy ISD). Post-processing includes:
   1. Drop rows with missing or physically invalid metadata
   2. Normalize station IDs and core metadata fields
2. Calculate pairwise distance, elevation, and station-name similarity matrices and save as NetCDF
   - Distance and elevation similarity use exponential decay
   - Horizontal distance uses spherical great-circle distance
3. Load hourly station CSV data with valid metadata, and merge duplicate stations
   - Metadata similarity is a weighted average of distance, elevation, and name similarity
   - Data similarity is the proportion of close values among overlapping observations
4. Save merged observations and station metadata coordinates in NetCDF format
"""

import argparse
from functools import partial
import logging
import multiprocessing
import os

import numpy as np
import pandas as pd
import xarray as xr
from algo.utils import configure_logging
from tqdm import tqdm

# Mean Earth radius (km) matching geopy.distance.EARTH_RADIUS
EARTH_RADIUS_KM = 6371.0087714150598
TARGET_VARIABLES = ("t", "td", "ws", "wd", "sp", "msl", "c", "ra1", "ra3", "ra6", "ra12", "ra24")

# URLs of the official station metadata files
URL_GHCNH_METADATA = (
    "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/doc/ghcnh-station-list.csv"
)
URL_ISD_HISTORY = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.txt"
logger = logging.getLogger(__name__)


def _clean_metadata(meta: pd.DataFrame, station_list) -> pd.DataFrame:
    """
    Filter to requested stations and drop rows with missing or physically invalid metadata.
    """
    stations = list(station_list)
    for col in ["STATION", "CALL", "STATION NAME", "CTRY", "LAT", "LON", "ELEV(M)"]:
        meta[col] = meta[col].str.strip()
    meta = meta.loc[meta["STATION"].isin(stations)].copy()

    meta["LAT"] = pd.to_numeric(meta["LAT"], errors="coerce")
    meta["LON"] = pd.to_numeric(meta["LON"], errors="coerce")
    meta["ELEV(M)"] = pd.to_numeric(meta["ELEV(M)"], errors="coerce")

    valid_text = (meta["STATION"] != "") & (meta["STATION NAME"] != "") & (meta["CTRY"] != "")
    valid_coord = (
        meta["LAT"].between(-90.0, 90.0)
        & meta["LON"].between(-180.0, 180.0)
        & ~((meta["LAT"] == 0.0) & (meta["LON"] == 0.0))
    )
    valid_elev = meta["ELEV(M)"].between(-450.0, 6000.0)

    meta = meta.loc[valid_text & valid_coord & valid_elev].drop_duplicates(subset=["STATION"], keep="first")
    meta["CALL"] = meta["CALL"].replace("", np.nan)
    return meta.loc[:, ["STATION", "CALL", "STATION NAME", "CTRY", "LAT", "LON", "ELEV(M)"]].set_index(
        "STATION", drop=True
    )


def _load_ghcnh_metadata(station_list) -> pd.DataFrame:
    """
    Load official GHCNh station metadata from NOAA.
    Keep keep_default_na=False so country code 'NA' (Namibia) is not parsed as NaN.
    """
    meta = pd.read_csv(
        URL_GHCNH_METADATA,
        usecols=["GHCN_ID", "LATITUDE", "LONGITUDE", "ELEVATION", "NAME", "ICAO", "ISO_CODE"],
        dtype=str,
        keep_default_na=False,
    ).rename(
        columns={
            "GHCN_ID": "STATION",
            "ICAO": "CALL",
            "NAME": "STATION NAME",
            "ISO_CODE": "CTRY",
            "LATITUDE": "LAT",
            "LONGITUDE": "LON",
            "ELEVATION": "ELEV(M)",
        }
    )
    return _clean_metadata(meta, station_list)


def _load_isd_metadata(station_list) -> pd.DataFrame:
    """
    Load official ISD station metadata from NOAA.
    """
    meta = pd.read_fwf(
        URL_ISD_HISTORY,
        skiprows=20,
        usecols=["USAF", "WBAN", "STATION NAME", "CTRY", "CALL", "LAT", "LON", "ELEV(M)"],
        dtype=str,
        keep_default_na=False,
    )
    meta["STATION"] = meta["USAF"].str.strip() + meta["WBAN"].str.strip()
    return _clean_metadata(meta, station_list)


def load_metadata(station_list, source="ghcnh"):
    """
    Load station metadata for GHCNh or ISD and return a normalized DataFrame indexed by STATION.
    """
    if source == "ghcnh":
        return _load_ghcnh_metadata(station_list)
    if source == "isd":
        return _load_isd_metadata(station_list)
    raise ValueError(f"Unsupported data source: {source}")


def _encode_name_bitmasks(names) -> np.ndarray:
    """
    Encode each station name's character set into uint64 bitmasks for vectorized Jaccard similarity.
    """
    unique_chars = sorted(set("".join(names)))
    num_words = max(1, (len(unique_chars) + 63) // 64)
    char_pos = {ch: (idx // 64, np.uint64(1 << (idx % 64))) for idx, ch in enumerate(unique_chars)}
    masks = np.zeros((len(names), num_words), dtype=np.uint64)
    for row_idx, name in enumerate(names):
        for ch in set(name):
            word_idx, bit = char_pos[ch]
            masks[row_idx, word_idx] |= bit
    return masks


def _great_circle_km_block(sin_lat1, cos_lat1, lon1, sin_lat2, cos_lat2, lon2) -> np.ndarray:
    """
    Compute spherical great-circle distances (km) between two sets of coordinates in radians.
    Uses the spherical Vincenty formula matching geopy.distance.great_circle.
    """
    dlon = lon1[:, None] - lon2[None, :]
    cos_dlon = np.cos(dlon)
    sin_dlon = np.sin(dlon)
    y = np.hypot(
        cos_lat2[None, :] * sin_dlon,
        cos_lat1[:, None] * sin_lat2[None, :] - sin_lat1[:, None] * cos_lat2[None, :] * cos_dlon,
    )
    x = sin_lat1[:, None] * sin_lat2[None, :] + cos_lat1[:, None] * cos_lat2[None, :] * cos_dlon
    return EARTH_RADIUS_KM * np.arctan2(y, x)


def calc_similarity(meta: pd.DataFrame, scale_dist=25, scale_elev=100, chunk_size=512) -> xr.Dataset:
    """
    Calculate pairwise distance, elevation, and station-name similarity matrices in float32.
    1. Distance similarity: great-circle distance with exponential decay.
    2. Elevation similarity: absolute elevation difference with exponential decay.
    3. Name similarity: character-set Jaccard index.
    """
    ids = meta.index.to_numpy()
    num = len(meta)
    lat_rad = np.radians(meta["LAT"].to_numpy(dtype=np.float64))
    lon_rad = np.radians(meta["LON"].to_numpy(dtype=np.float64))
    sin_lat = np.sin(lat_rad)
    cos_lat = np.cos(lat_rad)
    elev = meta["ELEV(M)"].to_numpy(dtype=np.float64)
    name_masks = _encode_name_bitmasks(meta["STATION NAME"].tolist())

    dist_sim = np.empty((num, num), dtype=np.float32)
    elev_sim = np.empty((num, num), dtype=np.float32)
    name_sim = np.empty((num, num), dtype=np.float32)

    for i0 in tqdm(range(0, num, chunk_size), desc="Calculating similarity"):
        i1 = min(i0 + chunk_size, num)
        dist_km = _great_circle_km_block(
            sin_lat[i0:i1], cos_lat[i0:i1], lon_rad[i0:i1], sin_lat[i0:], cos_lat[i0:], lon_rad[i0:]
        )
        dist_block = np.exp(-dist_km / scale_dist).astype(np.float32)
        elev_block = np.exp(-np.abs(elev[i0:i1, None] - elev[None, i0:]) / scale_elev).astype(np.float32)

        inter = np.bitwise_count(name_masks[i0:i1, None, :] & name_masks[None, i0:, :]).sum(axis=-1)
        union = np.bitwise_count(name_masks[i0:i1, None, :] | name_masks[None, i0:, :]).sum(axis=-1)
        name_block = np.divide(
            inter, union, out=np.ones_like(inter, dtype=np.float32), where=union > 0, casting="unsafe"
        ).astype(np.float32)

        dist_sim[i0:i1, i0:] = dist_block
        dist_sim[i0:, i0:i1] = dist_block.T
        elev_sim[i0:i1, i0:] = elev_block
        elev_sim[i0:, i0:i1] = elev_block.T
        name_sim[i0:i1, i0:] = name_block
        name_sim[i0:, i0:i1] = name_block.T

    np.fill_diagonal(dist_sim, 1.0)
    np.fill_diagonal(elev_sim, 1.0)
    np.fill_diagonal(name_sim, 1.0)

    coords = {"station1": ids, "station2": ids}
    return xr.Dataset(
        {
            "dist": (("station1", "station2"), dist_sim),
            "elev": (("station1", "station2"), elev_sim),
            "name": (("station1", "station2"), name_sim),
        },
        coords=coords,
    )


def _read_station_csv(stn: str, data_dir: str):
    """
    Read a single hourly station CSV; return None when empty or all-NaN.
    """
    fpath = os.path.join(data_dir, f"{stn}.csv")
    df = pd.read_csv(fpath, index_col="time")
    if df.empty or df.isna().all().all():
        return None
    times = pd.DatetimeIndex(pd.to_datetime(df.index)).to_numpy(dtype="datetime64[ns]")
    return stn, times, list(df.columns), df.to_numpy(dtype=np.float32)


def load_raw_data(data_dir: str, station_list, num_proc: int = 16) -> xr.Dataset:
    """
    Load hourly station CSV files in parallel and assemble a (station, time) float32 Dataset.
    """
    stations = [str(stn) for stn in station_list]
    reader = partial(_read_station_csv, data_dir=data_dir)
    records = []
    if num_proc == 1:
        for stn in tqdm(stations, desc="Loading data"):
            rec = reader(stn)
            if rec is not None:
                records.append(rec)
    else:
        with multiprocessing.Pool(num_proc) as pool:
            for rec in tqdm(pool.imap(reader, stations, chunksize=32), total=len(stations), desc="Loading data"):
                if rec is not None:
                    records.append(rec)

    if not records:
        raise ValueError(f"No non-empty station CSV files found in {data_dir}")

    valid_stations = [rec[0] for rec in records]
    all_times = np.unique(np.concatenate([rec[1] for rec in records]))
    present_cols = {col for rec in records for col in rec[2]}
    extra_cols = sorted(present_cols - set(TARGET_VARIABLES))
    var_names = list(TARGET_VARIABLES) + extra_cols

    arrays = {var: np.full((len(valid_stations), len(all_times)), np.nan, dtype=np.float32) for var in var_names}
    for stn_idx, (_, times, cols, values) in enumerate(records):
        time_idx = np.searchsorted(all_times, times)
        for col_idx, col in enumerate(cols):
            arrays[col][stn_idx, time_idx] = values[:, col_idx]

    return xr.Dataset(
        {var: (("station", "time"), arr) for var, arr in arrays.items()},
        coords={"station": np.asarray(valid_stations), "time": all_times},
    )


def calc_meta_similarity(similarity: xr.Dataset) -> xr.DataArray:
    """
    Calculate the metadata similarity according to horizontal distance, elevation, and name similarity.
    """
    meta_simi = (similarity["dist"] * 9 + similarity["elev"] * 1 + similarity["name"] * 5) / 15
    # Mask self-similarity on the diagonal while keeping off-diagonal entries symmetric for transitive search
    np.fill_diagonal(meta_simi.to_numpy(), np.nan)
    return meta_simi


MIN_COMMON_POINTS = 24


def need_merge(
    ts1: np.ndarray,
    ts2: np.ndarray,
    is_int1: bool,
    is_int2: bool,
    threshold: float = 0.7,
    min_common: int = MIN_COMMON_POINTS,
) -> bool:
    """
    Distinguish whether two stations need to be merged based on the similarity of their time series.
    Require at least min_common overlapping valid points to avoid zero division and tiny-overlap coincidences.
    """
    diff = np.abs(ts1 - ts2)
    valid = ~np.isnan(diff)
    num_common = int(valid.sum())
    if num_common < min_common:
        return False
    max_diff = 0.5 if (is_int1 or is_int2) else 0.1
    data_simi = int((diff[valid] <= max_diff).sum()) / num_common
    return data_simi >= threshold


def merge_pairs(arr1: np.ndarray, arr2: np.ndarray) -> np.ndarray:
    """
    Merge two station arrays of shape (num_vars, num_times).
    If there is only one variable, fill missing values in arr1 with arr2.
    If there are multiple variables, keep all variables from the same station at each timestep
    by selecting the station with more valid variables (breaking ties in favor of arr1).
    """
    if arr1.shape[0] == 1:
        return np.where(np.isnan(arr1), arr2, arr1)
    valid1 = np.sum(~np.isnan(arr1), axis=0)
    valid2 = np.sum(~np.isnan(arr2), axis=0)
    return np.where((valid1 >= valid2)[None, :], arr1, arr2)


def _build_candidate_lists(meta_simi: xr.DataArray, stations: np.ndarray, meta_simi_th: float) -> list[np.ndarray]:
    """
    Build per-station candidate index lists once for reuse across variable groups.
    """
    if np.array_equal(meta_simi.coords["station1"].to_numpy(), stations) and np.array_equal(
        meta_simi.coords["station2"].to_numpy(), stations
    ):
        simi_arr = meta_simi.to_numpy()
    else:
        simi_arr = meta_simi.sel(station1=stations, station2=stations).to_numpy()
    return [np.flatnonzero(simi_arr[idx] >= meta_simi_th) for idx in range(len(stations))]


def merge_stations(
    ds: xr.Dataset,
    meta_simi: xr.DataArray,
    main_var: str,
    appendant_var=None,
    meta_simi_th: float = 0.35,
    data_simi_th: float = 0.7,
    min_common: int = MIN_COMMON_POINTS,
    candidates_by_idx: list[np.ndarray] | None = None,
) -> xr.Dataset:
    """
    For ds, merge connected station components passing metadata and data similarity thresholds.
    Within each merged group, prioritize stations with more valid main_var observations.
    """
    stations = ds.coords["station"].to_numpy()
    times = ds.coords["time"].to_numpy()
    num_stations = len(stations)

    if candidates_by_idx is None:
        candidates_by_idx = _build_candidate_lists(meta_simi, stations, meta_simi_th)

    main_arr = ds[main_var].to_numpy()
    num_valid = np.sum(~np.isnan(main_arr), axis=1)
    is_int = np.zeros(num_stations, dtype=bool)
    for idx in range(num_stations):
        if num_valid[idx] > 0:
            vals = main_arr[idx]
            is_int[idx] = bool(np.all((vals[~np.isnan(vals)] % 1) < 1e-3))

    variables = [main_var] + list(appendant_var) if appendant_var else [main_var]
    var_stack = np.stack([ds[var].to_numpy() for var in variables], axis=1)

    is_merged = np.zeros(num_stations, dtype=bool)
    kept_stations = []
    merged_rows = []

    for stn_idx in tqdm(range(num_stations), desc=f"Merging {main_var}"):
        if is_merged[stn_idx]:
            continue
        group = [stn_idx]
        in_group = {stn_idx}
        stack = [(stn_idx, int(cand)) for cand in candidates_by_idx[stn_idx]]
        # If A and B should be merged, and B and C should be merged, merge all of them together
        while stack:
            src_idx, tgt_idx = stack.pop()
            if tgt_idx in in_group:
                continue
            if need_merge(
                main_arr[src_idx],
                main_arr[tgt_idx],
                bool(is_int[src_idx]),
                bool(is_int[tgt_idx]),
                threshold=data_simi_th,
                min_common=min_common,
            ):
                is_merged[tgt_idx] = True
                in_group.add(tgt_idx)
                group.append(tgt_idx)
                stack.extend((tgt_idx, int(cand)) for cand in candidates_by_idx[tgt_idx])

        kept_stations.append(stations[stn_idx])
        if len(group) == 1:
            merged_rows.append(var_stack[stn_idx])
        else:
            sorted_group = sorted(group, key=lambda idx: int(num_valid[idx]), reverse=True)
            stn_arr = var_stack[sorted_group[0]].copy()
            for target_idx in sorted_group[1:]:
                stn_arr = merge_pairs(stn_arr, var_stack[target_idx])
            merged_rows.append(stn_arr)

    stacked_out = np.stack(merged_rows, axis=0)
    return xr.Dataset(
        {var: (("station", "time"), stacked_out[:, var_idx, :]) for var_idx, var in enumerate(variables)},
        coords={"station": np.asarray(kept_stations), "time": times},
    )


def merge_all_variables(
    data: xr.Dataset, meta_simi: xr.DataArray, meta_simi_th: float = 0.35, data_simi_th: float = 0.7
) -> xr.Dataset:
    """
    Merge stations for each variable group.
    The key is the main variable used to compare, and the value is the list of appendant variables.
    """
    variables = {
        "t": ["td"],
        "ws": ["wd"],
        "sp": [],
        "msl": [],
        "c": [],
        "ra1": ["ra3", "ra6", "ra12", "ra24"],
    }
    candidates_by_idx = _build_candidate_lists(meta_simi, data.coords["station"].to_numpy(), meta_simi_th)
    merged = [
        merge_stations(
            data,
            meta_simi,
            var,
            app_vars,
            meta_simi_th=meta_simi_th,
            data_simi_th=data_simi_th,
            candidates_by_idx=candidates_by_idx,
        )
        for var, app_vars in variables.items()
    ]
    return xr.merge(merged, join="outer").dropna(dim="station", how="all")


def assign_meta_coords(ds: xr.Dataset, meta: pd.DataFrame) -> xr.Dataset:
    stations = ds.coords["station"].to_numpy().tolist()
    meta = meta.loc[stations]
    ds = ds.assign_coords(
        call=("station", meta["CALL"].fillna("").to_numpy(dtype=str)),
        name=("station", meta["STATION NAME"].to_numpy(dtype=str)),
        lat=("station", meta["LAT"].to_numpy(dtype=np.float32)),
        lon=("station", meta["LON"].to_numpy(dtype=np.float32)),
        elev=("station", meta["ELEV(M)"].to_numpy(dtype=np.float32)),
    )
    return ds


def main(args):
    station_list = [item.rsplit(".", 1)[0] for item in os.listdir(args.data_dir) if item.endswith(".csv")]
    meta = load_metadata(station_list, source=args.source)
    if meta.empty:
        raise ValueError(f"No stations with valid {args.source} metadata found in {args.data_dir}")
    logger.info(f"Loaded valid metadata for {len(meta)} out of {len(station_list)} stations (source={args.source})")

    similarity = calc_similarity(meta, scale_dist=args.scale_dist, scale_elev=args.scale_elev)
    os.makedirs(args.output_dir, exist_ok=True)
    similarity_path = os.path.join(args.output_dir, f"similarity_{args.scale_dist}km_{args.scale_elev}m.nc")
    similarity.to_netcdf(similarity_path)
    logger.info(f"Saved similarity to {similarity_path}")

    data = load_raw_data(args.data_dir, meta.index.tolist(), num_proc=args.num_proc)
    # some stations have no data, they have already been removed in load_raw_data
    valid_stations = data.coords["station"].to_numpy().tolist()
    meta = meta.loc[valid_stations]

    similarity = similarity.sel(station1=meta.index.values, station2=meta.index.values)
    meta_simi = calc_meta_similarity(similarity)
    merged = merge_all_variables(data, meta_simi, meta_simi_th=args.meta_simi_th, data_simi_th=args.data_simi_th)
    # Save all metadata information in the NetCDF file
    merged = assign_meta_coords(merged, meta)
    data_path = os.path.join(args.output_dir, "data.nc")
    merged.astype(np.float32).to_netcdf(data_path)
    logger.info(f"Saved data to {data_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o", "--output-dir", type=str, required=True, help="Directory of output similarity and data files"
    )
    parser.add_argument(
        "-d", "--data-dir", type=str, required=True, help="Directory of hourly station CSV files from the previous step"
    )
    parser.add_argument(
        "--source", type=str, choices=["ghcnh", "isd"], default="ghcnh", help="Observation data source"
    )
    parser.add_argument("--scale-dist", type=int, default=25, help="e-fold scale of distance similarity")
    parser.add_argument("--scale-elev", type=int, default=100, help="e-fold scale of elevation similarity")
    parser.add_argument("--meta-simi-th", type=float, default=0.35, help="Threshold of metadata similarity")
    parser.add_argument("--data-simi-th", type=float, default=0.7, help="Threshold of data similarity")
    parser.add_argument("--num-proc", type=int, default=16, help="Number of parallel processes")
    parser.add_argument("--verbose", type=int, default=1, help="Verbosity level (int >= 0)")
    parsed_args = parser.parse_args()
    if parsed_args.scale_dist <= 0 or parsed_args.scale_elev <= 0:
        parser.error("--scale-dist and --scale-elev must be positive")
    if parsed_args.num_proc < 1:
        parser.error("--num-proc must be at least 1")
    configure_logging(parsed_args.verbose)
    main(parsed_args)

"""
Convert raw GHCNh Parquet files to hourly station CSV files.
Parse temperature, dew point, wind, pressure, cloud, and precipitation.
Select nearest valid observations, with ra1 restricted to the ten minutes ending at each hour.
Parquet reading uses the project's pyarrow dependency.
"""

import argparse
import multiprocessing
import os
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from tqdm import tqdm


# Legacy QC rules for the core variables and target precipitation periods.
LEGACY_ERROR_GROUPS = [
    (["313", "314", "315", "322", "335", "343", "344", "346"], ["3", "7"]),
    (["220", "221", "222", "223", "347", "348"], ["3", "5"]),
]
CLOUD_COVER_COLUMNS = ["sky_condition"] + [
    f"sky_cover_{kind}_{number}" for kind in ["layer", "summation"] for number in range(1, 5)
]
PRECIPITATION_PERIODS = {
    "precipitation": 1,
    "precipitation_3_hour": 3,
    "precipitation_6_hour": 6,
    "precipitation_12_hour": 12,
    "precipitation_24_hour": 24,
}


def parse_temperature_pressure_col(data) -> pd.DataFrame:
    """
    Parse temperature/dew point (t/td, Celsius) and pressure (sp/msl, hPa).
    Keep original units without scaling or gap filling.
    Independently mask only exact source/QC combinations documented as erroneous or removed.
    Retain other codes, including missing, unknown, and combined QC codes.
    """
    raw_columns = []
    for col, var in [
        ("temperature", "t"),
        ("dew_point_temperature", "td"),
        ("station_level_pressure", "sp"),
        ("sea_level_pressure", "msl"),
    ]:
        source_col = f"{col}_Source_Code"
        quality_col = f"{col}_Quality_Code"
        data[var] = data[col].astype("Float32")
        for sources, flags in LEGACY_ERROR_GROUPS:
            invalid = data[source_col].isin(sources) & data[quality_col].isin(flags)
            data[var] = data[var].where(~invalid, pd.NA)
        raw_columns.extend([col, source_col, quality_col])
    return data.drop(columns=raw_columns)


def parse_wind_col(data) -> pd.DataFrame:
    """
    Parse wind direction in degrees and wind speed in m/s, without additional scaling.
    Mask known legacy errors, plus source 345 wind speed overflow/error flags (1/3).
    Set direction to zero for valid calm winds regardless of its QC, then require valid pairs.
    Measurement codes are not used. Sampling showed negligible gains.
    """
    data["wd"] = data["wind_direction"].astype("Int16")
    data["ws"] = data["wind_speed"].astype("Float32")
    data["wd"] = data["wd"].where(data["wd"] != 999, pd.NA)

    raw_columns = []
    for col, var in [("wind_direction", "wd"), ("wind_speed", "ws")]:
        source_col = f"{col}_Source_Code"
        quality_col = f"{col}_Quality_Code"
        for sources, flags in LEGACY_ERROR_GROUPS:
            invalid = data[source_col].isin(sources) & data[quality_col].isin(flags)
            data[var] = data[var].where(~invalid, pd.NA)
        raw_columns.extend([col, source_col, quality_col])

    invalid = data["wind_speed_Source_Code"].isin(["345"]) & data["wind_speed_Quality_Code"].isin(["1", "3"])
    data["ws"] = data["ws"].where(~invalid, pd.NA)
    calm = data["ws"] == 0
    data.loc[calm, "wd"] = 0

    # Same-row wind pairs may come from different sources.
    valid = data["ws"].notna() & data["wd"].notna()
    data["ws"] = data["ws"].where(valid, pd.NA)
    data["wd"] = data["wd"].where(valid, pd.NA)
    return data.drop(columns=raw_columns)


def parse_cloud_col(data) -> pd.DataFrame:
    """
    Parse total, four discrete layers, and both codes of four summation layers.
    Mask exact source/QC errors and keep only integer coverage codes 0-8.
    Take the row-wise maximum as Float32 c, without total priority or adding layers.
    Use GHCNh's numeric codes directly, including BKN:07 rather than the old GD coarse value 6.
    Opaque/lowest coverage, cloud heights/types, ceiling/CAVOK, and REM are not used.
    """

    def _parse_coverage(values: pd.Series, source: pd.Series, quality: pd.Series) -> pd.Series:
        values = values.astype("string")
        values = values.mask(values.eq("")).astype("Float64")
        valid = values.isin(range(9))
        for sources, flags in LEGACY_ERROR_GROUPS:
            valid &= ~(source.isin(sources) & quality.isin(flags))
        return values.where(valid, pd.NA).astype("Float32")

    candidates = []
    raw_columns = []
    for col in CLOUD_COVER_COLUMNS:
        source_col = f"{col}_Source_Code"
        quality_col = f"{col}_Quality_Code"
        raw = data[col].astype("string")
        quality = data[quality_col]
        if col == "sky_condition":
            values = [raw.str.split(";", n=1).str[0]]
            quality = quality.astype("string").str.split(";", n=1).str[0]
        elif col.startswith("sky_cover_summation_"):
            parts = raw.str.split(";", n=1)
            values = [parts.str[0].astype("string").str.split(":", n=1).str[-1], parts.str[1]]
        else:
            values = [raw.str.split(":", n=1).str[-1]]
        for value in values:
            candidates.append(_parse_coverage(value, data[source_col], quality))
        raw_columns.extend([col, source_col, quality_col])

    data["c"] = pd.concat(candidates, axis=1).max(axis=1).astype("Float32")
    return data.drop(columns=raw_columns)


def parse_precipitation_col(data) -> pd.DataFrame:
    """
    Parse one station's direct 1/3/6/12/24-hour amounts as Float32 in mm.
    Mask known source/QC errors, inaccurate/incomplete measurements, and explicit period mismatches.
    Source 382 Q is erroneous from 1996 onward; q is incomplete and A cannot represent one hour.
    Keep trace values unchanged and retain other codes, including estimated, suspect, and unknown codes.
    For ra1, reject FM16 but do not filter FM15 by minute or number of reports.
    Trust other report types' nominal periods and keep observation times unchanged.
    Consume source, quality, measurement, and report-type columns during parsing.
    Do not sum, difference, redistribute, or fill amounts from other precipitation fields.
    """
    raw_columns = ["precipitation_Report_Type"]
    for col, hours in PRECIPITATION_PERIODS.items():
        var = f"ra{hours}"
        source_col = f"{col}_Source_Code"
        quality_col = f"{col}_Quality_Code"
        measurement_col = f"{col}_Measurement_Code"
        source = data[source_col]
        quality = data[quality_col]
        measurement = data[measurement_col]
        invalid = pd.Series(False, index=data.index)
        for sources, flags in LEGACY_ERROR_GROUPS:
            invalid |= source.isin(sources) & (quality.isin(flags) | measurement.isin(["1"]))
        incomplete_sources, _ = LEGACY_ERROR_GROUPS[1]
        invalid |= source.isin(incomplete_sources) & measurement.isin(["I", "J"])

        hpd = source.isin(["382"])
        invalid |= hpd & quality.isin(["X", "N", "Y", "K", "G", "O", "Z", "M", "D", "q"])
        invalid |= hpd & quality.isin(["Q"]) & (data["DATE"].dt.year >= 1996)
        numeric_period = measurement.str.fullmatch(r"[0-9]+", na=False)
        matching_period = measurement.str.lstrip("0").isin([str(hours)])
        invalid |= hpd & numeric_period & ~matching_period

        if hours == 1:
            invalid |= hpd & quality.isin(["A"])
            report = data["precipitation_Report_Type"]
            invalid |= report.isin(["FM16"])

        data[var] = data[col].astype("Float32").where(~invalid, pd.NA)
        raw_columns.extend([col, source_col, quality_col, measurement_col])
    return data.drop(columns=raw_columns)


def parse_single_file(fpath, fpath_last_year):
    """
    Read a station file and apply each variable parser.
    """
    cols_var = [
        "temperature",
        "temperature_Source_Code",
        "temperature_Quality_Code",
        "dew_point_temperature",
        "dew_point_temperature_Source_Code",
        "dew_point_temperature_Quality_Code",
        "wind_direction",
        "wind_direction_Source_Code",
        "wind_direction_Quality_Code",
        "wind_speed",
        "wind_speed_Source_Code",
        "wind_speed_Quality_Code",
        "station_level_pressure",
        "station_level_pressure_Source_Code",
        "station_level_pressure_Quality_Code",
        "sea_level_pressure",
        "sea_level_pressure_Source_Code",
        "sea_level_pressure_Quality_Code",
    ]
    for col in CLOUD_COVER_COLUMNS:
        cols_var.extend([col, f"{col}_Source_Code", f"{col}_Quality_Code"])
    for col in PRECIPITATION_PERIODS:
        cols_var.extend([col, f"{col}_Source_Code", f"{col}_Quality_Code", f"{col}_Measurement_Code"])
    cols_var.append("precipitation_Report_Type")
    cols = ["DATE"] + cols_var

    def _load_parquet(path):
        data = pd.read_parquet(path, columns=cols)
        data["DATE"] = pd.to_datetime(data["DATE"], utc=True).dt.tz_localize(None)
        return data

    data = _load_parquet(fpath)
    if fpath_last_year is not None and os.path.exists(fpath_last_year):
        data_last_year = _load_parquet(fpath_last_year)
        data_last_year = data_last_year.loc[
            (data_last_year["DATE"].dt.month == 12) & (data_last_year["DATE"].dt.day == 31)
        ]
        data = pd.concat([data_last_year, data], ignore_index=True)

    data = parse_temperature_pressure_col(data)
    data = parse_wind_col(data)
    data = parse_cloud_col(data)
    data = parse_precipitation_col(data)

    data = data.rename(columns={"DATE": "time"})
    value_cols = [col for col in data.columns if col != "time"]
    data = data.sort_values("time").dropna(how="all", subset=value_cols)
    return data


def aggregate_to_hourly(data):
    """
    Round observations to the nearest hour and select the closest valid values.
    Use only time and parsed numeric values, without averaging or interpolation.
    Restrict ra1 to [hour - 10 minutes, hour], including the exact hour.
    Prefer the nearest complete same-row t/td pair; otherwise keep t alone, then td alone.
    """
    data["hour"] = data["time"].dt.round("h")
    hour_diff = (data["time"] - data["hour"]).dt.total_seconds()
    data["hour_dist"] = hour_diff.abs()
    data["ra1"] = data["ra1"].where(hour_diff.between(-600, 0), pd.NA)
    data = data.sort_values(["hour", "hour_dist"])

    paired = data[["t", "td"]].notna().all(axis=1)
    t_td = data.loc[paired].drop_duplicates("hour").set_index("hour")[["t", "td"]]
    data = data.groupby("hour").first()
    # Without a complete pair, do not combine temperature and dew point from different rows.
    data.loc[data["t"].notna(), "td"] = pd.NA
    data.update(t_td)

    data["time"] = data.index
    return data.drop(columns="hour_dist").reset_index(drop=True)


def post_process(data, year):
    """
    Set the UTC time index, order variables, and retain the target year.
    Omit hours with no remaining observations rather than filling a complete hourly grid.
    """
    data = data.set_index("time")
    sorted_ra_columns = sorted([col for col in data.columns if col.startswith("ra")], key=lambda x: int(x[2:]))
    other_columns = [item for item in ["t", "td", "ws", "wd", "sp", "msl", "c"] if item in data.columns]
    data = data[other_columns + sorted_ra_columns].sort_index()
    data = data[f"{year}-01-01":f"{year}-12-31"]
    return data.dropna(how="all")


def pipeline(input_path, output_dir, year, overwrite=True):
    """
    Process one station-year file and save hourly data under its GHCN station ID.
    """
    filename = os.path.basename(input_path)
    prefix = "GHCNh_"
    suffix = f"_{year}.parquet"
    if not filename.startswith(prefix) or not filename.endswith(suffix):
        raise ValueError(f"Unexpected GHCNh filename for year {year}: {filename}")
    station = filename.removeprefix(prefix).removesuffix(suffix)
    if not station:
        raise ValueError(f"Missing station ID in GHCNh filename: {filename}")
    output_path = os.path.join(output_dir, f"{station}.csv")
    if not overwrite and os.path.exists(output_path):
        return

    input_dir = os.path.dirname(input_path)
    if os.path.basename(input_dir) == str(year):
        input_path_last_year = os.path.join(
            os.path.dirname(input_dir), str(year - 1), f"GHCNh_{station}_{year - 1}.parquet"
        )
    else:
        input_path_last_year = None
    data = parse_single_file(input_path, input_path_last_year)
    data = aggregate_to_hourly(data)
    data = post_process(data, year)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_dir, prefix=f".{station}.csv.", suffix=".part", delete=False
        ) as file:
            temporary_path = Path(file.name)
            data.astype("Float32").to_csv(file, float_format="%.1f")
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main(args):
    input_dir = os.path.join(args.input_dir, str(args.year))
    input_list = [
        os.path.join(input_dir, name)
        for name in os.listdir(input_dir)
        if name.startswith("GHCNh_") and name.endswith(f"_{args.year}.parquet")
    ]
    if not input_list:
        raise ValueError(f"No GHCNh Parquet files found in {input_dir}")
    output_dir = os.path.join(args.output_dir, str(args.year))
    os.makedirs(output_dir, exist_ok=True)
    if args.num_proc == 1:
        for fpath in tqdm(input_list, desc="Processing files"):
            pipeline(fpath, output_dir=output_dir, year=args.year, overwrite=args.overwrite)
    else:
        func = partial(pipeline, output_dir=output_dir, year=args.year, overwrite=args.overwrite)
        with multiprocessing.Pool(args.num_proc) as pool:
            for _ in tqdm(pool.imap(func, input_list), total=len(input_list), desc="Processing files"):
                pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input-dir", type=str, required=True, help="Parent directory of GHCNh Parquet files")
    parser.add_argument("-o", "--output-dir", type=str, required=True, help="Parent directory of hourly CSV files")
    parser.add_argument("-y", "--year", type=int, required=True, help="Target year")
    parser.add_argument("--num-proc", type=int, default=16, help="Number of parallel processes")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    parsed_args = parser.parse_args()
    if parsed_args.num_proc < 1:
        parser.error("--num-proc must be at least 1")
    main(parsed_args)

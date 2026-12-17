# Data Processing and Quality Control

The Python scripts in this directory download, standardize, merge, and quality-control surface station observations for WeatherReal. Following NOAA's transition from the retired Integrated Surface Database (ISD) to the [Global Historical Climatology Network hourly (GHCNh)](https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly) dataset, **GHCNh is now the default data source**, while the legacy ISD scripts and options are retained for historical reference and reproducibility.

## Environment Setup

From the repository root, install the locked Python environment with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --locked
```

Once installed, you can run scripts either by activating the created virtual environment (`source .venv/bin/activate`, then running `python ...`) or directly via `uv run python ...`.

## Workflow (GHCNh Default)

The pipeline consists of four sequential steps:

1. **Download raw observations** — `download_GHCNh.py` downloads per-station annual GHCNh Parquet files from NOAA (supporting resume by file size, retries, and atomic writes).
   ```bash
   python quality_control/download_GHCNh.py -o /path/to/raw_ghcnh -y 2023
   ```
2. **Convert to hourly station CSVs** — `raw_GHCNh_to_hourly.py` parses core meteorological variables (`t, td, ws, wd, sp, msl, c, ra1, ra3, ra6, ra12, ra24`), applies source-specific upstream quality-flag filtering, and aggregates observations to hourly timestamps.
   ```bash
   python quality_control/raw_GHCNh_to_hourly.py -i /path/to/raw_ghcnh -o /path/to/hourly_ghcnh -y 2023
   ```
3. **Merge duplicate stations** — `station_merging.py` loads official NOAA station metadata (`--source ghcnh` by default), computes pairwise distance/elevation/name similarity matrices (`similarity_*.nc`), and merges duplicate stations into `data.nc`.
   ```bash
   python quality_control/station_merging.py -d /path/to/hourly_ghcnh/2023 -o /path/to/merged_ghcnh/2023
   ```
4. **Run quality control** — `quality_control.py` applies WeatherReal's quality control algorithms using the merged observations, the similarity matrix from step 3, and reanalysis data interpolated to the same stations and timestamps.
   ```bash
   python quality_control/quality_control.py \
     --obs-path /path/to/merged_ghcnh/2023/data.nc \
     --rnl-path /path/to/era5_on_stations_2023.nc \
     --similarity-path /path/to/merged_ghcnh/2023/similarity_25km_100m.nc \
     --output-path /path/to/qc_ghcnh/2023/data.nc
   ```

## Legacy ISD Support

The original ISD scripts are retained alongside the GHCNh pipeline:
- `download_ISD.py` (historical reference; NOAA's legacy HTTP directory now redirects to the archived S3 bucket)
- `raw_ISD_to_hourly.py` (converts raw ISD CSV files to hourly CSVs)
- `station_merging.py --source isd` (merges hourly ISD CSVs using `isd-history.txt`)

For details of the core quality control methodology, please refer to the [WeatherReal paper](https://arxiv.org/html/2409.09371) (originally based on ISD; an updated version covering the transition to GHCNh is planned).

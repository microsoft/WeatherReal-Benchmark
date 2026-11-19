"""
Download raw GHCNh Parquet data from NOAA without parsing or modifying observations.
All available stations for the year are saved under output_dir/year with their original filenames.
Existing files are skipped and counted as successful only when their size matches the server.
Use --overwrite to redownload existing files even when their size matches.
"""

import argparse
import logging
import multiprocessing
import sys
import time
import xml.etree.ElementTree as ET
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import requests
from tqdm import tqdm
from algo.utils import configure_logging


URL_DATA = "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/"
MAX_ATTEMPTS = 3

# Disable the logging from urllib3
logging.getLogger("urllib3.connectionpool").setLevel(logging.CRITICAL)
logger = logging.getLogger(__name__)


def list_files(year):
    """
    List Parquet filenames and sizes using NOAA's paginated S3-compatible API.
    """
    prefix = f"hourly/access/by-year/{year}/parquet/"
    params = {"prefix": prefix, "max-keys": 1000}
    namespace = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    file_list = []

    while True:
        for attempt in range(MAX_ATTEMPTS):
            try:
                with requests.get(URL_DATA, params=params, timeout=30) as response:
                    response.raise_for_status()
                    root = ET.fromstring(response.content)
                break
            except (requests.RequestException, ET.ParseError):
                if attempt == MAX_ATTEMPTS - 1:
                    raise
                time.sleep(2**attempt)
        else:
            raise RuntimeError("NOAA directory listing retry loop completed without a response")

        if root.tag != f"{{{namespace['s3']}}}ListBucketResult":
            raise ValueError("Unexpected NOAA directory listing")
        for item in root.findall("s3:Contents", namespace):
            key = item.findtext("s3:Key", namespaces=namespace)
            size = item.findtext("s3:Size", namespaces=namespace)
            if key is None or size is None:
                raise ValueError("Missing filename or size in NOAA directory listing")
            if not key.startswith(prefix):
                continue
            filename = key.removeprefix(prefix)
            if filename.startswith("GHCNh_") and filename.endswith(f"_{year}.parquet") and "/" not in filename:
                file_list.append((filename, int(size)))

        truncated = root.findtext("s3:IsTruncated", namespaces=namespace)
        if truncated == "false":
            return file_list
        if truncated != "true":
            raise ValueError("Missing or invalid pagination status in NOAA directory listing")
        marker = root.findtext("s3:NextMarker", namespaces=namespace)
        if not marker or marker <= params.get("marker", ""):
            raise ValueError("Missing or non-advancing marker in NOAA directory listing")
        params["marker"] = marker


def download_file(file_info, url, output_dir, overwrite=False):
    filename, expected_size = file_info
    output_path = Path(output_dir) / filename
    if not overwrite and output_path.is_file() and output_path.stat().st_size == expected_size:
        return True

    for attempt in range(MAX_ATTEMPTS):
        temporary_path = None
        try:
            with requests.get(url + filename, stream=True, timeout=30) as response:
                response.raise_for_status()
                with NamedTemporaryFile(dir=output_dir, prefix=f".{filename}.", suffix=".part", delete=False) as file:
                    temporary_path = Path(file.name)
                    downloaded_size = 0
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        file.write(chunk)
                        downloaded_size += len(chunk)
                if downloaded_size != expected_size:
                    raise requests.RequestException(
                        f"Expected {expected_size} bytes, received {downloaded_size}"
                    )
            temporary_path.replace(output_path)
            return True
        except requests.RequestException as error:
            if attempt == MAX_ATTEMPTS - 1:
                logger.warning(f"Could not download {filename}: {error}")
                return False
        except OSError as error:
            logger.warning(f"Could not save {filename}: {error}")
            return False
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        time.sleep(2**attempt)
    return False


def download_GHCNh(year, file_list, output_dir, num_proc, overwrite=False):
    """
    Download the listed files without parsing Parquet or applying quality control.
    """
    logger.info("Start downloading")
    output_dir = Path(output_dir) / str(year)
    output_dir.mkdir(parents=True, exist_ok=True)

    url = URL_DATA + f"hourly/access/by-year/{year}/parquet/"
    func = partial(download_file, url=url, output_dir=output_dir, overwrite=overwrite)
    if num_proc == 1:
        successful_downloads = sum(func(item) for item in tqdm(file_list, desc="Downloading files"))
    else:
        with multiprocessing.Pool(num_proc) as pool:
            successful_downloads = sum(tqdm(pool.imap(func, file_list), total=len(file_list), desc="Downloading files"))

    logger.info(f"Successfully downloaded or already present {successful_downloads} out of {len(file_list)} files")
    return successful_downloads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o", "--output-dir", type=str, required=True, help="Parent directory to save the downloaded data"
    )
    parser.add_argument("-y", "--year", type=int, default=pd.Timestamp.now().year, help="Year to download")
    parser.add_argument("--overwrite", action="store_true", help="Redownload files even when their size matches")
    parser.add_argument("--verbose", type=int, default=1, help="Verbosity level (int >= 0)")
    parser.add_argument("--num-proc", type=int, default=16, help="Number of parallel processes")
    args = parser.parse_args()
    if args.num_proc < 1:
        parser.error("--num-proc must be at least 1")
    configure_logging(args.verbose)

    file_list = list_files(args.year)
    logger.info(f"Found {len(file_list)} stations for year {args.year}")
    if not file_list:
        logger.error(f"No GHCNh Parquet files found for year {args.year}")
        sys.exit(1)
    successful_downloads = download_GHCNh(args.year, file_list, args.output_dir, args.num_proc, args.overwrite)
    if successful_downloads != len(file_list):
        failed_downloads = len(file_list) - successful_downloads
        logger.error(f"Failed to download {failed_downloads} out of {len(file_list)} files")
        sys.exit(1)


if __name__ == "__main__":
    main()

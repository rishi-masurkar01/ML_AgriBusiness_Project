"""NASA POWER Agroclimatology Daily Point Ingestion Client (v2.10.5).

Downloads daily meteorological and solar radiation series for a specified
coordinate, computes and prints its SHA-256 digest, and saves an immutable
Bronze JSON without overwriting an existing snapshot by default.
Schema validation and checksum verification are performed downstream via
`src/preprocessing/pipeline.py` and `sha256sum -c data/raw/checksums.sha256`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
DEFAULT_PARAMS = (
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "PRECTOTCORR",
    "RH2M",
    "ALLSKY_SFC_SW_DWN",
    "WS2M",
)


def fetch_nasa_power_daily(
    latitude: float = 19.9975,
    longitude: float = 73.7898,
    start: str = "20160101",
    end: str = "20251231",
    parameters: Iterable[str] = DEFAULT_PARAMS,
    output_path: str | Path = "data/raw/nasa_power_nashik_2016_2025.json",
    overwrite: bool = False,
) -> dict:
    """Download NASA POWER daily AG community payload and compute SHA-256.

    Refuses to overwrite an existing snapshot unless overwrite=True because
    fresh NASA POWER responses include new processing timestamps and produce
    a different SHA-256 checksum.
    """
    out_file = Path(output_path)
    if out_file.exists() and not overwrite:
        raise FileExistsError(
            f"Snapshot already exists at {out_file}. Pass overwrite=True or a "
            "new output_path to avoid altering the verified Bronze checksum."
        )

    query = urlencode(
        {
            "parameters": ",".join(parameters),
            "community": "AG",
            "longitude": longitude,
            "latitude": latitude,
            "start": start,
            "end": end,
            "format": "JSON",
            "time-standard": "LST",
        }
    )
    url = f"{BASE_URL}?{query}"
    req = Request(url, headers={"User-Agent": "ML_AgriBusiness_Project/1.0"})
    with urlopen(req, timeout=60) as resp:
        raw_bytes = resp.read()

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_bytes(raw_bytes)

    digest = hashlib.sha256(raw_bytes).hexdigest()
    payload = json.loads(raw_bytes.decode("utf-8"))
    print(f"Saved {out_file} ({len(raw_bytes):,} bytes) | SHA-256: {digest}")
    return payload


if __name__ == "__main__":
    fetch_nasa_power_daily()

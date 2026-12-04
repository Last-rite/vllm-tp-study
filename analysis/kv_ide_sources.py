"""Download pinned, public editor traces to the private local data directory."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote

import requests

WORK = Path("../kv-four-arm-work/ide-screen")
CROWD = "p-doom/crowd-code-dataset-0.1"
REV = "8ba8613628dcb96bbc70817656908ab76212f2d2"
HUMAN = "hsseinmz/realhumaneval"
HREV = "022f90390fddc07b9f6c5bb275127d084b994efc"


def rank(path):
    return sha256(("ide-screen-v1/" + path).encode()).hexdigest()


def download(repo, rev, path, dest):
    if not dest.exists():
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{quote(path)}"
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        dest.with_suffix(".tmp").write_bytes(response.content)
        dest.with_suffix(".tmp").replace(dest)


def fetch():
    WORK.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/api/datasets/{CROWD}/tree/{REV}"
    response = requests.get(url, params=dict(recursive="true", limit=1000), timeout=30)
    response.raise_for_status()
    sessions = sorted(
        (f["path"] for f in response.json() if f["path"].endswith("/source.csv")),
        key=rank,
    )
    assert len(sessions) == 349
    (WORK / "sessions.json").write_text(json.dumps(sessions))

    def get(path):
        download(CROWD, REV, path, WORK / (rank(path) + ".csv"))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(get, sessions[:128]))
    download(HUMAN, HREV, "autocomplete/autocomplete_data.csv", WORK / "realhuman.csv")


if __name__ == "__main__":
    fetch()

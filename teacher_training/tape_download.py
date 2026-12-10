"""Download the TAPE authors' ogbn-arxiv feature releases from their public Drive."""

import argparse
import concurrent.futures
import hashlib
import time
from pathlib import Path

import requests


HERE = Path(__file__).resolve().parent
# Section 4 of https://github.com/XiaoxinHe/TAPE links the parent Drive folder.
# ogbn-arxiv/microsoft = TA and ogbn-arxiv2/microsoft = E in the authors' code.
FILES = {
    "ta_s0.pred": ("1APw6hnOtdMFa5rXhhC9520ZmoXhytDDr", 13547440),
    "ta_s1.pred": ("1AVjT-gvWoi-oG6gSouGFqyTYxbgFrVwY", 13547440),
    "ta_s2.pred": ("1V_NWBAGXI4i6u6kVSowuuilEmYS4mjUA", 13547440),
    "explanation_s0.pred": ("1WUsYI3MM-K9mtB9mPnqJlh9DalHB8a1l", 13547440),
    "explanation_s1.pred": ("1jAImJfoM7EQubWZZFTXLDbZ2vsOK0TKR", 13547440),
    "explanation_s2.pred": ("1uivNxXc80Q6TWHnJchBgBoN9lao4LSqw", 13547440),
    "ta_s0.emb": ("137uBunrp0jsiG_AFvlcCME4kbldGDkLW", 260110848),
    "explanation_s0.emb": ("1jnKdDYT_F9Fx9w29h1uD6aeDm_JK0kDi", 260110848),
    "responses.zip": ("1A6mZSFzDIhJU795497R6mAAM2Y9qutI5", 132347245),
}
# SHA-256 of the public files used by these experiments, recorded on download.
DIGESTS = {
    "ta_s0.pred": "5df1e4ce6cff17fc5e6dd54733a9bed0d572c05c283fd45fa502ac2722ab7263",
    "ta_s1.pred": "a3617cc4a7fb9292923cc00c81b7346b1a0cfca9721f996ebbce14ad29c6ce46",
    "ta_s2.pred": "9e0185810d77920d5b02079fc63ac4e1b6a8dce56eae93f4b2220031f36f469e",
    "explanation_s0.pred": "01d18e3288f564d1efcbc513755fe2074367a9f58c5a6e98bed6c2b1c99207cd",
    "explanation_s1.pred": "dbc2ed52a6baee20b0c3899bda25ae538f333e4f1bc966774ff4e9cd5a4fc696",
    "explanation_s2.pred": "79dbbf16a5d4e60585defb8f21f7b709805c03ef9c6a0252467f5a763c27e124",
    "ta_s0.emb": "452baea3d5ff4cf19789e9751084128fbedb5fb0ac2720ad3bffb1469eb731a5",
    "explanation_s0.emb": "ef133a53dc92e825330ee1589d8712585bc6d2cfc0a2f1d18daaba6344e7c53e",
    "responses.zip": "80f00db2710052e3fe9edf2c89c7c22fac2895b0ad3c08b2cd7bea58859b97ab",
}


def verify(path, name):
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != DIGESTS[name]:
        raise ValueError(f"File differs from the experimental TAPE snapshot: {path}")


def download(item, folder):
    name, (identifier, size) = item
    dst = folder / ("tape_" + name)
    if dst.exists() and dst.stat().st_size == size:
        verify(dst, name)
        return
    temp = dst.with_suffix(dst.suffix + ".part")
    with requests.Session() as session, temp.open("ab") as out:
        while out.tell() < size:
            start = out.tell()
            end = min(start + (12 << 20), size) - 1
            for attempt in range(4):
                try:
                    params = dict(id=identifier, export="download", confirm="t", offset=start)
                    response = session.get("https://drive.usercontent.google.com/download",
                                           params=params, headers={"Range": f"bytes={start}-{end}"},
                                           timeout=(20, 90))
                    response.raise_for_status()
                    if (response.status_code != 206 or
                            response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}" or
                            len(response.content) != end + 1 - start):
                        raise ValueError(f"Unexpected response for {name} at {start}")
                    out.write(response.content)
                    out.flush()
                    break
                except (requests.RequestException, ValueError):
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt)
    if temp.stat().st_size != size:
        raise ValueError(f"Size mismatch for {name}")
    verify(temp, name)
    temp.replace(dst)
    print(name, size, DIGESTS[name], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE / "data")
    p.add_argument("--files", nargs="+", choices=FILES, default=list(FILES))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        work = [pool.submit(download, (name, FILES[name]), args.output) for name in args.files]
        for completed in concurrent.futures.as_completed(work):
            completed.result()


if __name__ == "__main__":
    main()

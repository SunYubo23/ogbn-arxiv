"""Download the published SimTeG input tensors and verify each Git LFS SHA-256."""
import argparse
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


HERE = Path(__file__).resolve().parent
REVISION = "8a82f0b45528a824972bce838577abf1f0175e2b"
VIEWS = {
    "simteg_e5": ("ogbn-arxiv/e5-large", "3d696e0d1f2ffe5584d30bd45560ce7efe7952870986326caf5b6f3ebbd98329"),
    "tape_e5": ("ogbn-arxiv-tape/e5-large", "bec42c92ae23971e1e853d46eb3e70e4105e8ceea082e009e4b706c49118edd1"),
    "tape_roberta": ("ogbn-arxiv-tape/all-roberta-large-v1", "f031535fae27e9788b093b9e0bc135cbbbb6825dd6fce99dfa252943f212c5ba"),
    "original_roberta": ("ogbn-arxiv/all-roberta-large-v1", "f49d95c9cda09a57b3b95dcdea6bd2163932d752b9fa1930d94572ff79948937"),
}


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(view, host, folder):
    name, expected = VIEWS[view]
    output = folder / f"{view}.pt"
    if output.exists() and checksum(output) == expected:
        print(f"{view} already verified", flush=True)
        return
    partial = output.with_suffix(".pt.partial")
    url = f"{host}/datasets/vermouthdky/SimTeG/resolve/{REVISION}/{name}/main/cached_embs/x_embs.pt"
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "20", "--max-time", "2400",
                    "--continue-at", "-", "--output", str(partial), url], check=True)
    if checksum(partial) != expected:
        raise ValueError(f"Checksum mismatch for {partial}")
    partial.replace(output)
    print(f"{view} verified {expected}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="https://huggingface.co")
    parser.add_argument("--output", type=Path, default=HERE / "data")
    parser.add_argument("--views", choices=list(VIEWS), nargs="+", default=list(VIEWS))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(download, view, args.host, args.output) for view in args.views]
        for future in futures:
            future.result()
    ranks = args.output / "simteg_gpt_candidates.csv"
    expected = "bbf78fbae7803e35b7cf8deae816e745fb2ca2f6275a9b09c65c482ca4c2a2d3"
    if not ranks.exists() or checksum(ranks) != expected:
        partial = ranks.with_suffix(".csv.partial")
        url = "https://raw.githubusercontent.com/vermouthdky/SimTeG/main/src/misc/gpt_preds/ogbn-arxiv.csv"
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--output", str(partial), url], check=True)
        if checksum(partial) != expected:
            raise ValueError("The published GPT candidate file differs from the experimental snapshot")
        partial.replace(ranks)


if __name__ == "__main__":
    main()

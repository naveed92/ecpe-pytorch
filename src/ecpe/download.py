"""Download the ECPE corpora and word vectors from the repositories of their authors.

The files are not part of this repository. They are fetched at pinned commits and
checked against known SHA-256 digests::

    python -m ecpe.download            # both languages, into ./data
    python -m ecpe.download --lang en
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import urllib.request
from pathlib import Path

from ecpe.data import CORPUS_FILE, EMBEDDING_FILE, LANGUAGES

logger = logging.getLogger(__name__)

SOURCES = {
    # Xia and Ding (ACL 2019), https://github.com/NUSTM/ECPE
    "cn": {
        "base_url": "https://raw.githubusercontent.com/NUSTM/ECPE/"
        "c4cf99359c5b5f0726d712e5843f47c96683c020/data_combine/",
        "files": {
            CORPUS_FILE: "eb3138a67a59beb0076e839736d7b70df77b9f0ff3a4183cfb3d8ed83582a756",
            EMBEDDING_FILE: "52c19e78f0846d71dd86c428433dbc12a67afd854a176eb4d076fe2da354af88",
        },
    },
    # Singh et al. (WASSA 2021), https://github.com/Aaditya-Singh/E2E-ECPE
    "en": {
        "base_url": "https://raw.githubusercontent.com/Aaditya-Singh/E2E-ECPE/"
        "b85d8dce70d90243fc7081fe878c60e785e713e8/data_combine_eng/",
        "files": {
            CORPUS_FILE: "7cca9401cd16fc4ee1d1953577fb5361e082b8b5eab1471b51e0f110c150f52a",
            EMBEDDING_FILE: "b08504d9b27638564fcd46ba0827c9106cf08da2457fe646186cb2ca70d90486",
        },
    },
}


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_language(lang, data_dir="data", force=False):
    """Fetch the corpus and word vectors of one language into ``<data_dir>/<lang>/``.

    Files that are already present with the expected digest are kept unless ``force``.
    Raises ``ValueError`` if a downloaded file does not match its digest.
    """
    source = SOURCES[lang]
    target_dir = Path(data_dir) / lang
    target_dir.mkdir(parents=True, exist_ok=True)

    for name, expected in source["files"].items():
        target = target_dir / name
        if target.exists() and not force and sha256_of(target) == expected:
            logger.info("%s is up to date", target)
            continue

        url = source["base_url"] + name
        logger.info("Downloading %s", url)
        partial = target.with_name(target.name + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "ecpe-download"})
        with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as out:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                out.write(chunk)

        actual = sha256_of(partial)
        if actual != expected:
            partial.unlink()
            raise ValueError(f"Checksum mismatch for {url}: expected {expected}, got {actual}")
        os.replace(partial, target)
        logger.info("Saved %s", target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lang", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--force", action="store_true", help="download even if the file is present")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for lang in args.lang:
        download_language(lang, args.data_dir, args.force)


if __name__ == "__main__":
    main()

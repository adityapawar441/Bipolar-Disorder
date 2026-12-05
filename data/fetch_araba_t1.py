"""Fetch the 43 original bipolar/control structural T1s in Zenodo record 3935636.

From the project root: python -m data.fetch_araba_t1 PATH_TO_CACHE
Ariadna Besga, Manuel Graña and Darya Chyzhyk (2020),
DOI 10.5281/zenodo.3935636, CC BY 4.0.
"""

import argparse
import bisect
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import IncompleteRead
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile
import zlib


RECORD = "3935636"
ARCHIVE = "T1_preprocessed.zip"
ARCHIVE_BYTES = 5_280_797_009
ARCHIVE_MD5 = "eb5e39011f533a1a06966beb8379db7c"
ORIGINALS_SHA256 = "155f45c7da1a1236ff6c508c9be7fbfe697c34106f31599c84cf18507d364633"
URL = f"https://zenodo.org/records/{RECORD}/files/{ARCHIVE}"
SOURCE = f"https://zenodo.org/records/{RECORD}"


def verify_originals(subjects):
    checksum_list = "\n".join(row["archive_member"] + " " + row["sha256"] for row in subjects)
    if hashlib.sha256(checksum_list.encode()).hexdigest() != ORIGINALS_SHA256:
        raise ValueError("The original scan checksums differ from the verified release")


def training_participants(destination):
    subjects = json.loads((destination / "provenance.json").read_bytes())["subjects"]
    verify_originals(subjects)
    people = []
    for row in subjects:
        name = Path(row["archive_member"]).name.removesuffix(".nii.gz")
        group = {"tb": "bipolar", "crl": "control"}[name.split("_")[0]]
        path = destination / "raw" / group / f"{name}_T1w.nii.gz"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError("A local training scan differs from the pinned original.")
        people.append((name, group))
    return people


class RangeReader(io.RawIOBase):
    """Seek the ZIP directory and read individual members without retrieving the bundle."""

    def __init__(self):
        super().__init__()
        self.offset = 0
        self.block_start = 0
        self.block = b""

    def tell(self):
        return self.offset

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        position = (0, self.offset, ARCHIVE_BYTES)[whence] + offset
        if position < 0:
            raise OSError("Negative ZIP offset")
        self.offset = position
        return position

    def fetch(self, start, stop):
        if not 0 <= start < stop <= ARCHIVE_BYTES or stop - start > 40_000_000:
            raise ValueError("Requested range is outside the expected member sizes")
        headers = {"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"}
        request = Request(f"{URL}?start={start}&end={stop - 1}", headers=headers)
        for attempt in range(5):
            try:
                with urlopen(request, timeout=90) as source:
                    expected = f"bytes {start}-{stop - 1}/{ARCHIVE_BYTES}"
                    if source.status != 206 or source.headers.get("Content-Range") != expected:
                        raise ValueError("Host did not return the requested range of the pinned archive")
                    block = source.read(stop - start + 1)
                    if len(block) != stop - start:
                        raise OSError("Incomplete archive range")
                    self.block_start, self.block = start, block
                    return
            except (OSError, URLError, IncompleteRead) as error:
                if isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504):
                    raise
                if attempt == 4:
                    raise
                time.sleep(2 ** (attempt + 1))

    def read(self, size=-1):
        end = ARCHIVE_BYTES if size < 0 else min(ARCHIVE_BYTES, self.offset + size)
        if end <= self.offset:
            return b""
        if self.offset < self.block_start or end > self.block_start + len(self.block):
            self.fetch(self.offset, end)
        begin = self.offset - self.block_start
        count = end - self.offset
        self.offset = end
        return self.block[begin:begin + count]


def fetch(destination):
    with urlopen(f"https://zenodo.org/api/records/{RECORD}", timeout=45) as source:
        record = json.load(source)
    item = next(f for f in record["files"] if f["key"] == ARCHIVE)
    if (item["size"], item["checksum"]) != (ARCHIVE_BYTES, f"md5:{ARCHIVE_MD5}"):
        raise ValueError("Zenodo no longer advertises the pinned release archive")
    manifest = {"source": SOURCE, "doi": "10.5281/zenodo.3935636", "license": "CC BY 4.0",
                "authors": ["Ariadna Besga", "Manuel Graña", "Darya Chyzhyk"],
                "archive": ARCHIVE, "published_archive_md5": ARCHIVE_MD5, "subjects": []}
    with RangeReader() as reader, zipfile.ZipFile(reader) as archive:
        members = archive.infolist()
        offsets = sorted([m.header_offset for m in members] + [archive.start_dir])
        wanted = []
        for member in members:
            match = re.search(r"(?:^|/)T1_original/((crl|tb)_\d+)\.nii\.gz$", member.filename)
            if match:
                participant, code = match.groups()
                wanted.append((participant, "bipolar" if code == "tb" else "control", member))
        if (len({p for p, _, _ in wanted}), sum(g == "bipolar" for _, g, _ in wanted),
                sum(g == "control" for _, g, _ in wanted)) != (43, 24, 19):
            raise ValueError("Unexpected number of original T1 scans in the pinned release")

        archive_lock = Lock()

        def fetch_subject(item):
            pid, group, member = item
            path = destination / "raw" / group / f"{pid}_T1w.nii.gz"
            data = path.read_bytes() if path.is_file() else b""
            if len(data) != member.file_size or zlib.crc32(data) != member.CRC:
                stop = offsets[bisect.bisect_right(offsets, member.header_offset)]
                with RangeReader() as local:
                    local.fetch(member.header_offset, stop)
                    with archive_lock:
                        # ZIP checks each member against the pinned directory. The
                        # network reads run independently; only decoding shares a cursor.
                        reader.block_start, reader.block = local.block_start, local.block
                        data = archive.read(member)
                path.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=path.parent) as staging:
                    partial = Path(staging) / path.name
                    partial.write_bytes(data)
                    partial.replace(path)
            return {"participant_id": pid, "diagnosis": group, "archive_member": member.filename,
                    "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

        with ThreadPoolExecutor(max_workers=3) as pool:
            for entry in pool.map(fetch_subject, sorted(wanted)):
                manifest["subjects"].append(entry)
                print(f"{len(manifest['subjects'])}/43", flush=True)
    if len({row["sha256"] for row in manifest["subjects"]}) != 43:
        raise ValueError("Duplicate scan bytes in the training cohort")
    verify_originals(manifest["subjects"])
    (destination / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    fetch(parser.parse_args().destination)

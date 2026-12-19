"""Copy just the unreadable training JPEG from the official FracAtlas v6 ZIP."""

import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image, ImageFile


ARCHIVE = "https://ndownloader.figshare.com/files/43283628"
ARCHIVE_SIZE = 338412750
MEMBER = "images/Non_fractured/IMG0001960.jpg"


class HttpZip(io.RawIOBase):
    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.offset = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.offset, io.SEEK_END: self.size}[whence]
        self.offset = base + offset
        if self.offset < 0:
            raise OSError("negative ZIP offset")
        return self.offset

    def read(self, size=-1):
        available = max(0, self.size - self.offset)
        count = available if size < 0 else min(size, available)
        if not count:
            return b""
        end = self.offset + count - 1
        header = f"bytes={self.offset}-{end}"
        request = urllib.request.Request(self.url, headers={"Range": header})
        with urllib.request.urlopen(request, timeout=40) as response:
            expected = f"bytes {self.offset}-{end}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise OSError(f"Expected {expected}; got {response.headers.get('Content-Range')}")
            data = response.read(count)
        if len(data) != count:
            raise OSError("Incomplete ZIP range")
        self.offset += count
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overlay", type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(HttpZip(ARCHIVE, ARCHIVE_SIZE)) as archive:
        matches = [name for name in archive.namelist() if name.endswith("/" + MEMBER) or name == MEMBER]
        if len(matches) != 1:
            raise ValueError(f"Expected one archive member for {MEMBER}, got {matches}")
        data = archive.read(matches[0])
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        result = {"archive": ARCHIVE, "member": matches[0], "relative_path": MEMBER,
                  "size": len(data), "dimensions": image.size, "sha256": hashlib.sha256(data).hexdigest()}
    target = args.overlay / MEMBER
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    (args.overlay / "provenance.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result, flush=True)


if __name__ == "__main__":
    main()

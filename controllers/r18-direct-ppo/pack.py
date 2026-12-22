"""Build a portable Linux x86-64 shadow test bundle from the repository."""
import hashlib
from pathlib import Path
import tarfile
import io
from r18 import ARCHIVE_HASH, BUNDLE, HERE, LIB_HASH, check_hash, verify

def main():
    verify()
    base = "Hnuter-R18-CPU-amd64"
    dest = Path(base + ".tar.gz")
    archive = HERE.parents[1] / "deploy/n150_offboard/artifacts" / (BUNDLE + ".tar.gz")
    check_hash(archive.read_bytes(), ARCHIVE_HASH, archive.name)
    resources = {
        "lib/libonnxruntime.so.1.20.1": "lib/libonnxruntime.so.1",
        "licenses/onnxruntime.LICENSE": "licenses/onnxruntime.LICENSE",
        "licenses/onnxruntime.ThirdPartyNotices.txt": "licenses/onnxruntime.ThirdPartyNotices.txt",
    }
    names = [row.split("  ", 1)[1] for row in (HERE / "SHA256SUMS").read_text().splitlines()]
    with tarfile.open(dest, "x:gz") as package, tarfile.open(archive, "r:gz") as source:
        for name in names + ["SHA256SUMS", "README.md", "pack.py", "cases.csv", "models.json"]:
            package.add(HERE / name, arcname=base + "/" + name, recursive=False)
        for src, dst in resources.items():
            with source.extractfile(BUNDLE + "/" + src) as stream:
                data = stream.read()
            if dst.startswith("lib/"):
                check_hash(data, LIB_HASH, dst)
            entry = tarfile.TarInfo(base + "/" + dst)
            entry.size = len(data)
            package.addfile(entry, io.BytesIO(data))
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    Path(dest.name + ".sha256").write_text(f"{digest}  {dest.name}\n")
    print(dest, digest)

if __name__ == "__main__":
    main()

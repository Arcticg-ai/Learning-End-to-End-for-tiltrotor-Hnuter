import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent


def include(p):
    return p.is_file() and not any(
        x.startswith(".") or x in ("__pycache__", "runs", "SHA256SUMS")
        for x in p.relative_to(root).parts
    )


(root / "SHA256SUMS").write_text(
    "".join(
        hashlib.sha256(p.read_bytes()).hexdigest()
        + "  "
        + str(p.relative_to(root))
        + "\n"
        for p in sorted(root.rglob("*"))
        if include(p)
    )
)

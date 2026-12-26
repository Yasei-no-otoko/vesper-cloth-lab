"""Copy only the application and its runtime resources to the static web root."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
STATIC = (
    "index.html", "favicon.svg", "assets/atelier.vcz", "assets/rig.wasm",
    "assets/caslon.woff2", "assets/dmsans.woff2",
    "assets/caslon-OFL.txt", "assets/dmsans-OFL.txt",
    "assets/cover.jpg", "assets/share.jpg", "assets/studio.mp4",
)
MODULES = ("app", "camera", "contact", "controls", "geometry", "preview",
           "renderer", "rig", "solver", "studio", "ui", "unpack")
SHADERS = ("geometry-field", "geometry-pose", "geometry", "resolve",
           "solver", "studio", "textiles")


def collect(origin):
    names = [*STATIC, *(f"src/{s}.js" for s in MODULES),
             *(f"src/{s}.wgsl" for s in SHADERS), "src/preview.css", "src/ui.css"]
    files = {name: (ROOT / name).read_bytes() for name in names}
    if files["assets/rig.wasm"][:8] != b"\0asm\x01\x00\x00\x00":
        raise ValueError("Missing WebAssembly module")
    if files["assets/atelier.vcz"][:2] != b"\x1f\x8b":
        raise ValueError("Missing compact pattern")
    if files["assets/studio.mp4"][4:8] != b"ftyp":
        raise ValueError("Missing WebGPU preview")
    if origin:
        dest = urlparse(origin)
        if dest.scheme != "https" or not dest.hostname or dest.path not in ("", "/") or dest.query or dest.fragment:
            raise ValueError("Provide an HTTPS site origin")
        origin = "https://" + dest.hostname
        html = files["index.html"].decode("utf-8").replace(
            'content="./assets/share.jpg"', f'content="{origin}/assets/share.jpg"')
        html = html.replace('  <title>', f'  <link rel="canonical" href="{origin}/">\n'
                            f'  <meta property="og:url" content="{origin}/">\n  <title>')
        files["index.html"] = html.encode("utf-8")
    for path, contents in files.items():
        if not path.endswith((".js", ".wgsl", ".html", ".css")):
            continue
        text = contents.decode("utf-8")
        if re.search(r"(?:127\.0\.0\.1|localhost|[A-Z]:[\\/]|rayQueryEXT|accelerationStructureEXT|__qa\b)", text):
            raise ValueError(f"Unexpected development data or unsupported shader in {path}")
    return files


def stage(output, origin):
    dest = output.resolve()
    if dest.name != "dist":
        raise ValueError("Use a dist directory")
    files = collect(origin)
    # A clean allowlist keeps source tools, native fixtures and private logs off the site.
    extra = [p for p in dest.rglob("*") if p.is_symlink() or
             p.is_file() and p.relative_to(dest).as_posix() not in files]
    if extra:
        raise ValueError(f"Unexpected files in output, use an empty directory: {extra}")
    digest = hashlib.sha256()
    size = 0
    for path, contents in sorted(files.items()):
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.read_bytes() != contents:
            target.write_bytes(contents)
        digest.update(path.encode("utf-8") + b"\0" + hashlib.sha256(contents).digest())
        size += len(contents)
    print(json.dumps({"files": len(files), "bytes": size,
                      "without_preview_media": size - sum(len(files[x]) for x in STATIC[-3:]),
                      "tree_sha256": digest.hexdigest()}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--origin", default=None)
    args = ap.parse_args()
    stage(args.out, args.origin)

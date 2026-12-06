"""Provision private recognition artifacts and buffalo_l during Vercel builds.

The two participant model files must come from a private HTTPS artifact source.
Their signed URLs and SHA-256 values are supplied only as build environment
variables. No artifact contents or signed URLs are printed to build logs.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import shutil
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = PROJECT_ROOT / ".vercel-runtime"
MARKER_NAME = ".provisioned-by-vercel-build"
BUFFALO_URL = (
    "https://github.com/deepinsight/insightface/releases/download/"
    "model-zoo/buffalo_l.zip"
)
BUFFALO_SHA256 = "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"
BUFFALO_MAX_ARCHIVE_BYTES = 320 * 1024 * 1024
BUFFALO_MAX_UNPACKED_BYTES = 400 * 1024 * 1024
PICKLE_MAX_BYTES = 5 * 1024 * 1024
BUFFALO_FILES = {
    "1k3d68.onnx",
    "2d106det.onnx",
    "det_10g.onnx",
    "genderage.onnx",
    "w600k_r50.onnx",
}
SKIMAGE_VENDOR_DIR = PROJECT_ROOT / "_vendor"
SKIMAGE_STUB_MARKER = ".scikit-image-stubs-provisioned"


def _required_private_source(name: str) -> tuple[str, str]:
    url = os.environ.get(f"{name}_URL", "")
    digest = os.environ.get(f"{name}_SHA256", "").lower()
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise RuntimeError(f"Required private build variable {name}_URL is missing or not HTTPS.")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise RuntimeError(f"Required private build variable {name}_SHA256 must be a SHA-256 hex digest.")
    return url, digest


def _download(url: str, destination: Path, max_bytes: int, expected_sha256: str) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "face-recognition-vercel-build/1"})
    digest = hashlib.sha256()
    total = 0
    try:
        with urllib.request.urlopen(request, timeout=90) as response, destination.open("wb") as output:
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > max_bytes:
                raise RuntimeError("A private model artifact exceeds its configured size limit.")
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > max_bytes:
                    raise RuntimeError("A model artifact exceeded its configured size limit.")
                digest.update(chunk)
                output.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        # Do not expose a signed URL in build logs or an exception traceback.
        raise RuntimeError(
            "A model artifact download failed or exceeded its configured size limit."
        ) from None
    if total == 0 or digest.hexdigest() != expected_sha256:
        destination.unlink(missing_ok=True)
        raise RuntimeError("A downloaded model artifact was empty or failed its SHA-256 check.")


def _extract_buffalo(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    found: set[str] = set()
    unpacked = 0
    try:
        with zipfile.ZipFile(archive_path) as archive:
            for item in archive.infolist():
                if item.is_dir() or Path(item.filename).name not in BUFFALO_FILES:
                    continue
                name = Path(item.filename).name
                if name in found or item.file_size <= 0:
                    raise RuntimeError("The buffalo_l archive has duplicate or invalid model files.")
                unpacked += item.file_size
                if unpacked > BUFFALO_MAX_UNPACKED_BYTES:
                    raise RuntimeError("The buffalo_l archive exceeds its unpacked size limit.")
                found.add(name)
                target = destination / name
                with archive.open(item) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
    except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
        shutil.rmtree(destination, ignore_errors=True)
        raise RuntimeError("The official buffalo_l model archive could not be safely extracted.") from exc
    if found != BUFFALO_FILES:
        shutil.rmtree(destination, ignore_errors=True)
        raise RuntimeError("The buffalo_l archive did not contain the complete expected model pack.")


def _copy_scikit_image_stubs(destination: Path) -> int:
    """Stage scikit-image type stubs at the Vercel vendor path."""
    spec = importlib.util.find_spec("skimage")
    if spec is None or spec.origin is None:
        raise RuntimeError("scikit-image is not installed in the Vercel build environment.")

    source_dir = Path(spec.origin).resolve().parent
    stub_files = sorted(source_dir.rglob("*.pyi"))
    has_root_stub = any(
        path.name == "__init__.pyi" and path.parent == source_dir
        for path in stub_files
    )
    if not stub_files or not has_root_stub:
        raise RuntimeError("The installed scikit-image package is missing its required stub files.")

    destination.mkdir(parents=True, exist_ok=True)
    for source in stub_files:
        target = destination / source.relative_to(source_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return len(stub_files)


def _provision_scikit_image_stubs() -> int:
    marker = SKIMAGE_VENDOR_DIR / SKIMAGE_STUB_MARKER
    if SKIMAGE_VENDOR_DIR.exists() and not marker.is_file():
        raise RuntimeError(
            "Refusing to write scikit-image stubs into an unmarked _vendor directory."
        )

    count = _copy_scikit_image_stubs(SKIMAGE_VENDOR_DIR / "skimage")
    SKIMAGE_VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    marker.write_text("Generated by scripts/provision_vercel_assets.py\n", encoding="utf-8")
    return count


def main() -> None:
    svm_url, svm_sha = _required_private_source("FACE_SVM_MODEL")
    encoder_url, encoder_sha = _required_private_source("FACE_LABEL_ENCODER")

    if RUNTIME_DIR.exists() and not (RUNTIME_DIR / MARKER_NAME).is_file():
        raise RuntimeError("Refusing to replace an unmarked .vercel-runtime directory.")

    skimage_stub_count = _provision_scikit_image_stubs()

    with tempfile.TemporaryDirectory(prefix=".vercel-model-staging-", dir=PROJECT_ROOT) as temp_name:
        staging = Path(temp_name) / ".vercel-runtime"
        model_dir = staging / "models"
        buffalo_dir = staging / "insightface" / "models" / "buffalo_l"
        model_dir.mkdir(parents=True)

        _download(svm_url, model_dir / "svm_model.pkl", PICKLE_MAX_BYTES, svm_sha)
        _download(encoder_url, model_dir / "label_encoder.pkl", PICKLE_MAX_BYTES, encoder_sha)
        archive_path = Path(temp_name) / "buffalo_l.zip"
        _download(BUFFALO_URL, archive_path, BUFFALO_MAX_ARCHIVE_BYTES, BUFFALO_SHA256)
        _extract_buffalo(archive_path, buffalo_dir)
        archive_path.unlink(missing_ok=True)
        (staging / MARKER_NAME).write_text("Generated by scripts/provision_vercel_assets.py\n", encoding="utf-8")

        backup = Path(temp_name) / "previous-runtime"
        if RUNTIME_DIR.exists():
            RUNTIME_DIR.rename(backup)
        try:
            staging.rename(RUNTIME_DIR)
        except Exception:
            if backup.exists() and not RUNTIME_DIR.exists():
                backup.rename(RUNTIME_DIR)
            raise
        if backup.exists():
            shutil.rmtree(backup)

    print(
        "Private SVM, label encoder, buffalo_l assets, and "
        f"{skimage_stub_count} scikit-image stubs were provisioned for the Vercel Function."
    )


if __name__ == "__main__":
    main()

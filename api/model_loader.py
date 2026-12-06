"""Private, lazy-loaded model access. Pickles must be trusted local artifacts."""

from __future__ import annotations

import os
import threading
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from insightface.app import FaceAnalysis

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VERCEL_RUNTIME_DIR = PROJECT_ROOT / ".vercel-runtime"
CONFIGURED_MODEL_DIR = os.environ.get("MODEL_DIR")
ON_VERCEL = (
    os.environ.get("VERCEL") == "1"
    or (VERCEL_RUNTIME_DIR / ".provisioned-by-vercel-build").is_file()
    or (
        CONFIGURED_MODEL_DIR is not None
        and Path(CONFIGURED_MODEL_DIR).expanduser().resolve()
        == (VERCEL_RUNTIME_DIR / "models").resolve()
    )
)
if ON_VERCEL:
    # These are build inputs only. Drop them from the running Function process.
    for _secret_name in (
        "FACE_SVM_MODEL_URL",
        "FACE_SVM_MODEL_SHA256",
        "FACE_LABEL_ENCODER_URL",
        "FACE_LABEL_ENCODER_SHA256",
    ):
        os.environ.pop(_secret_name, None)
MODEL_DIR = Path(
    os.environ.get(
        "MODEL_DIR",
        VERCEL_RUNTIME_DIR / "models" if ON_VERCEL else PROJECT_ROOT / "models",
    )
).expanduser().resolve()
EXPECTED_EMBEDDING_FEATURES = 512
BUFFALO_L_FILES = (
    "1k3d68.onnx",
    "2d106det.onnx",
    "det_10g.onnx",
    "genderage.onnx",
    "w600k_r50.onnx",
)
_face_analyzer = None
_face_analyzer_lock = threading.Lock()


@lru_cache(maxsize=1)
def load_classifier_and_encoder():
    """Load the supplied trusted classifier/encoder and verify their interface."""
    classifier_path = MODEL_DIR / "svm_model.pkl"
    encoder_path = MODEL_DIR / "label_encoder.pkl"
    for path in (classifier_path, encoder_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError("The private recognition model files are missing or empty.")

    # joblib/pickle can execute code while loading. These files are trusted because
    # they were exported by the participant's own training process.
    classifier = joblib.load(classifier_path)
    label_encoder = joblib.load(encoder_path)

    if not hasattr(classifier, "predict") or not hasattr(classifier, "n_features_in_"):
        raise RuntimeError("The saved classifier does not expose the expected prediction interface.")
    if int(classifier.n_features_in_) != EXPECTED_EMBEDDING_FEATURES:
        raise RuntimeError("The saved classifier input size does not match buffalo_l embeddings.")
    if not hasattr(label_encoder, "inverse_transform") or not hasattr(label_encoder, "classes_"):
        raise RuntimeError("The saved label encoder does not expose the expected decoding interface.")

    classifier_classes = np.asarray(classifier.classes_)
    if classifier_classes.ndim != 1 or classifier_classes.size != len(label_encoder.classes_):
        raise RuntimeError("The saved classifier classes and label encoder are inconsistent.")
    try:
        label_encoder.inverse_transform(classifier_classes)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("The saved classifier classes cannot be decoded by the label encoder.") from exc

    return classifier, label_encoder


def get_face_analyzer():
    """Initialize buffalo_l once per process using CPU ONNX Runtime."""
    global _face_analyzer
    if _face_analyzer is None:
        with _face_analyzer_lock:
            if _face_analyzer is None:
                default_root = (
                    VERCEL_RUNTIME_DIR / "insightface"
                    if ON_VERCEL
                    else Path.home() / ".insightface"
                )
                insightface_root = Path(
                    os.environ.get("INSIGHTFACE_ROOT", default_root)
                ).expanduser().resolve()
                if ON_VERCEL:
                    model_pack = insightface_root / "models" / "buffalo_l"
                    missing = [
                        filename
                        for filename in BUFFALO_L_FILES
                        if not (model_pack / filename).is_file()
                    ]
                    if missing:
                        raise RuntimeError(
                            "The build-time buffalo_l model pack is incomplete; "
                            "live model downloads are disabled."
                        )
                analyzer = FaceAnalysis(
                    name="buffalo_l",
                    root=str(insightface_root),
                    providers=["CPUExecutionProvider"],
                )
                analyzer.prepare(ctx_id=-1, det_size=(640, 640))
                _face_analyzer = analyzer
    return _face_analyzer

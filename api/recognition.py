"""In-memory image validation, face detection, embedding, and prediction."""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import re
from functools import lru_cache
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from api.errors import InputValidationError
from api.model_loader import (
    EXPECTED_EMBEDDING_FEATURES,
    get_face_analyzer,
    load_classifier_and_encoder,
)

MAX_IMAGE_BYTES = 3 * 1024 * 1024
MAX_IMAGE_SIDE = 4096
MAX_IMAGE_PIXELS = 12_582_912
DATA_URL_PATTERN = re.compile(
    r"^data:(image/(?:jpeg|png|webp));base64,([A-Za-z0-9+/]*={0,2})$",
    re.IGNORECASE,
)
MIME_TO_PIL_FORMAT = {
    "image/jpeg": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP",
}


@lru_cache(maxsize=2)
def _approved_participant_names(raw_mapping: str) -> dict[str, str]:
    if not raw_mapping:
        return {}
    try:
        mapping = json.loads(raw_mapping)
    except json.JSONDecodeError:
        mapping = None

    if not isinstance(mapping, dict) or any(
        not isinstance(label, str)
        or not label.strip()
        or not isinstance(name, str)
        or not name.strip()
        for label, name in mapping.items()
    ):
        logging.getLogger(__name__).warning(
            "APPROVED_PARTICIPANT_DISPLAY_NAMES is invalid; participant IDs will be shown."
        )
        return {}
    return {label: name.strip() for label, name in mapping.items()}


def _decode_data_url(data_url: str) -> tuple[bytes, str]:
    match = DATA_URL_PATTERN.fullmatch(data_url)
    if not match:
        raise InputValidationError(
            "invalid_image_format",
            "Use a base64 JPEG, PNG, or WebP image data URL.",
        )
    mime_type = match.group(1).lower()
    encoded = match.group(2)
    if len(encoded) > ((MAX_IMAGE_BYTES + 2) // 3) * 4:
        raise InputValidationError("image_too_large", "The image must be 3 MiB or smaller.", 413)
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InputValidationError("invalid_image_data", "The image data is not valid base64.") from exc
    if not image_bytes:
        raise InputValidationError("empty_image", "The image data is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise InputValidationError("image_too_large", "The image must be 3 MiB or smaller.", 413)
    return image_bytes, mime_type


def _decode_image(image_bytes: bytes, declared_mime: str) -> np.ndarray:
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            if source.format != MIME_TO_PIL_FORMAT[declared_mime]:
                raise InputValidationError(
                    "image_type_mismatch", "The data URL type does not match the image content."
                )
            width, height = source.size
            if (
                width < 1
                or height < 1
                or width > MAX_IMAGE_SIDE
                or height > MAX_IMAGE_SIDE
                or width * height > MAX_IMAGE_PIXELS
            ):
                raise InputValidationError(
                    "image_dimensions_too_large",
                    "The image dimensions are too large. Resize it and try again.",
                )
            rgb_image = np.asarray(source.convert("RGB"), dtype=np.uint8)
    except InputValidationError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise InputValidationError("invalid_image", "The image could not be decoded.") from exc
    return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)


def recognize_data_url(data_url: str) -> dict:
    """Run one consented capture without writing image or embedding data to disk."""
    image_bytes, mime_type = _decode_data_url(data_url)
    image = _decode_image(image_bytes, mime_type)
    del image_bytes

    try:
        faces = get_face_analyzer().get(image)
    finally:
        del image

    face_count = len(faces)
    if face_count == 0:
        return {
            "ok": True,
            "status": "no_face",
            "face_count": 0,
            "embedding_dimensions": None,
            "prediction": None,
        }
    if face_count > 1:
        return {
            "ok": True,
            "status": "multiple_faces",
            "face_count": face_count,
            "embedding_dimensions": None,
            "prediction": None,
        }

    embedding = np.asarray(faces[0].embedding, dtype=np.float32)
    if embedding.ndim != 1 or embedding.size != EXPECTED_EMBEDDING_FEATURES:
        raise RuntimeError("The face embedding has an unexpected shape.")
    if not np.isfinite(embedding).all():
        raise RuntimeError("The face embedding contains invalid numeric values.")

    classifier, label_encoder = load_classifier_and_encoder()
    encoded_prediction = classifier.predict(embedding.reshape(1, -1))
    decoded_prediction = label_encoder.inverse_transform(encoded_prediction)
    raw_class = encoded_prediction[0]
    class_index = raw_class.item() if isinstance(raw_class, np.generic) else raw_class
    if not isinstance(class_index, (int, np.integer)):
        raise RuntimeError("The classifier returned an unsupported participant class.")
    if class_index < 0 or class_index >= len(label_encoder.classes_):
        raise RuntimeError("The classifier returned a class outside the label encoder.")

    class_label = decoded_prediction[0]
    if isinstance(class_label, np.generic):
        class_label = class_label.item()
    del decoded_prediction
    participant_id = f"P-{int(class_index) + 1:03d}"
    approved_names = _approved_participant_names(
        os.environ.get("APPROVED_PARTICIPANT_DISPLAY_NAMES", "")
    )
    participant_name = (
        approved_names.get(class_label) if isinstance(class_label, str) else None
    )

    prediction = {"participant_id": participant_id}
    if participant_name:
        prediction["participant_name"] = participant_name
    result = {
        "ok": True,
        "status": "prediction",
        "face_count": 1,
        "embedding_dimensions": int(embedding.size),
        "prediction": prediction,
        "notice": (
            "This is a model prediction, not a verified identity or confidence score. "
            "Compatibility with the original training preprocessing is not established."
        ),
    }
    del embedding, encoded_prediction
    return result

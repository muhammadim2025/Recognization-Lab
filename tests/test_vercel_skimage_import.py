from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import scripts.provision_vercel_assets as provision_vercel_assets

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class VercelScikitImageImportTest(unittest.TestCase):
    def test_insightface_imports_with_vercel_vendor_stubs(self) -> None:
        spec = importlib.util.find_spec("skimage")
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.origin)
        source_dir = Path(spec.origin).resolve().parent
        expected_stubs = {
            path.relative_to(source_dir)
            for path in source_dir.rglob("*.pyi")
        }
        self.assertIn(Path("__init__.pyi"), expected_stubs)

        config = json.loads((PROJECT_ROOT / "vercel.json").read_text(encoding="utf-8"))
        include_files = config["functions"]["api/index.py"]["includeFiles"]
        if isinstance(include_files, str):
            include_files = include_files.strip("{}").split(",")
        self.assertTrue(
            "_vendor/skimage/__init__.pyi" in include_files
            or "_vendor/skimage/**/*.pyi" in include_files
        )
        self.assertIn("_vendor/skimage/**/*.pyi", include_files)

        with tempfile.TemporaryDirectory(prefix="vercel-skimage-vendor-") as temp_name:
            vendor_dir = Path(temp_name) / "_vendor"
            skimage_dir = vendor_dir / "skimage"
            vendor_dir.mkdir()
            (vendor_dir / provision_vercel_assets.SKIMAGE_STUB_MARKER).write_text(
                "test fixture\n", encoding="utf-8"
            )
            shutil.copytree(
                source_dir,
                skimage_dir,
                ignore=shutil.ignore_patterns("*.pyi", "*.pyc", "__pycache__"),
            )
            self.assertFalse(any(skimage_dir.rglob("*.pyi")))

            missing_stub_result = self._import_insightface(vendor_dir)
            self.assertNotEqual(missing_stub_result.returncode, 0)
            self.assertIn("non-existent stub", missing_stub_result.stderr)

            with patch.object(
                provision_vercel_assets, "SKIMAGE_VENDOR_DIR", vendor_dir
            ):
                self.assertEqual(
                    provision_vercel_assets._provision_scikit_image_stubs(),
                    len(expected_stubs),
                )
            self.assertEqual(
                {path.relative_to(skimage_dir) for path in skimage_dir.rglob("*.pyi")},
                expected_stubs,
            )

            result = self._import_insightface(vendor_dir)
            self.assertEqual(result.returncode, 0, result.stderr)

    def _import_insightface(self, vendor_dir: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "sys.path.insert(0, sys.argv[-1]); "
                    "from insightface.app import FaceAnalysis; "
                    "import skimage.transform; "
                    "assert FaceAnalysis.__name__ == 'FaceAnalysis'"
                ),
                str(vendor_dir),
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )


if __name__ == "__main__":
    unittest.main()

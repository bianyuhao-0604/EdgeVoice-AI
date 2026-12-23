import io
from pathlib import Path
import tarfile
import tempfile
import unittest

from scripts.download_tts import extract_archive, validate_model_dir


class DownloadTTSTests(unittest.TestCase):
    def test_model_dir_requires_vits_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(FileNotFoundError, "model.onnx"):
                validate_model_dir(Path(temp_dir))

    def test_model_dir_accepts_required_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir)
            for name in ("model.onnx", "lexicon.txt", "tokens.txt"):
                (model_dir / name).write_bytes(b"asset")

            self.assertEqual(validate_model_dir(model_dir), model_dir)

    def test_extract_rejects_parent_traversal(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            archive = Path(temp_dir) / "bad.tar.bz2"
            with tarfile.open(archive, "w:bz2") as output:
                member = tarfile.TarInfo("../escape")
                member.size = 1
                output.addfile(member, io.BytesIO(b"x"))

            with self.assertRaisesRegex(ValueError, "unsafe"):
                extract_archive(archive, Path(temp_dir) / "output")

    def test_extract_rejects_links(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            archive = Path(temp_dir) / "link.tar.bz2"
            with tarfile.open(archive, "w:bz2") as output:
                member = tarfile.TarInfo("vits-melo-tts-zh_en/link")
                member.type = tarfile.SYMTYPE
                member.linkname = "target"
                output.addfile(member)

            with self.assertRaisesRegex(ValueError, "unsafe"):
                extract_archive(archive, Path(temp_dir) / "output")

    def test_extracts_valid_model_archive(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            archive = Path(temp_dir) / "model.tar.bz2"
            with tarfile.open(archive, "w:bz2") as output:
                for name in ("model.onnx", "lexicon.txt", "tokens.txt"):
                    member = tarfile.TarInfo(f"vits-melo-tts-zh_en/{name}")
                    member.size = 1
                    output.addfile(member, io.BytesIO(b"x"))

            model_dir = extract_archive(archive, Path(temp_dir) / "models")

            self.assertTrue((model_dir / "model.onnx").is_file())
            self.assertEqual(model_dir.name, "vits-melo-tts-zh_en")


if __name__ == "__main__":
    unittest.main()

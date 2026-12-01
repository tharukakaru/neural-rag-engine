import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from pypdf import PdfWriter
from pdf_processor import PDFProcessor


class TestPDFProcessor(unittest.TestCase):

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            PDFProcessor().extract("missing.pdf")

    def test_invalid_extension(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.txt"
            path.write_text("Example")

            with self.assertRaises(ValueError):
                PDFProcessor().extract(path)

    def test_blank_pdf(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=200, height=200)

            with path.open("wb") as file:
                writer.write(file)

            pages = PDFProcessor().extract(path)
            self.assertEqual(len(pages), 1)
            self.assertEqual(pages[0]["page"], 1)
            self.assertEqual(PDFProcessor().process(path), [])


if __name__ == "__main__":
    unittest.main()

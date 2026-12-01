import unittest
from document_processor import DocumentProcessor


class TestDocumentProcessor(unittest.TestCase):

    def test_chunking(self):
        processor = DocumentProcessor(3, 1)
        self.assertEqual(
            processor.chunk("one two three four five"),
            ["one two three", "three four five"]
        )

    def test_empty_text(self):
        self.assertEqual(DocumentProcessor().chunk(""), [])

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            DocumentProcessor(10, 10)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            DocumentProcessor().load_text("missing-file.txt")


if __name__ == "__main__":
    unittest.main()

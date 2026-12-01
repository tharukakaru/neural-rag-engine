from pathlib import Path
from pypdf import PdfReader
from document_processor import DocumentProcessor


class PDFProcessor:
    def __init__(self, chunk_size=200, overlap=40):
        self.processor = DocumentProcessor(chunk_size, overlap)

    def extract(self, path):
        file = Path(path)

        if not file.is_file():
            raise FileNotFoundError(path)

        if file.suffix.lower() != ".pdf":
            raise ValueError("Only PDF files are supported")

        reader = PdfReader(file)

        return [
            {
                "page": index + 1,
                "text": page.extract_text() or ""
            }
            for index, page in enumerate(reader.pages)
        ]

    def process(self, path):
        results = []

        for page in self.extract(path):
            for chunk in self.processor.chunk(page["text"]):
                results.append({
                    "source": Path(path).name,
                    "page": page["page"],
                    "text": chunk
                })

        return results

from pathlib import Path


class DocumentProcessor:
    def __init__(self, chunk_size=200, overlap=40):
        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive")

        if not 0 <= overlap < chunk_size:
            raise ValueError("Invalid overlap")

        self.chunk_size = chunk_size
        self.overlap = overlap

    def load_text(self, path):
        file = Path(path)

        if not file.is_file():
            raise FileNotFoundError(path)

        return file.read_text(encoding="utf-8-sig")

    def chunk(self, text):
        words = text.split()
        chunks = []
        step = self.chunk_size - self.overlap

        for start in range(0, len(words), step):
            end = min(start + self.chunk_size, len(words))
            chunks.append(" ".join(words[start:end]))

            if end == len(words):
                break

        return chunks

    def process(self, path):
        return self.chunk(self.load_text(path))

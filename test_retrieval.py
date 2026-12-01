import unittest
from retrieval import RetrievalEngine


class TestRetrievalEngine(unittest.TestCase):

    def setUp(self):
        self.engine = RetrievalEngine([
            "Machine learning and neural networks",
            "Retrieval augmented generation",
            "Python web development"
        ])

    def test_relevant_document(self):
        results = self.engine.search("retrieval")
        self.assertEqual(
            results[0]["document"],
            "Retrieval augmented generation"
        )

    def test_unknown_query(self):
        self.assertEqual(self.engine.search("xyzabc"), [])

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            self.engine.search("Python", top_k=0)

    def test_empty_documents(self):
        with self.assertRaises(ValueError):
            RetrievalEngine([])

    def test_top_k(self):
        results = self.engine.search("learning", top_k=1)
        self.assertLessEqual(len(results), 1)


if __name__ == "__main__":
    unittest.main()

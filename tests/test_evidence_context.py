import unittest

from scripts.generation.gemini_generator import format_evidence
from scripts.retrieval.evidence_context import expand_contexts


class WordTokenizer:
    def encode(self, text, **kwargs):
        return text.split()


def chunk(doc_id, index, text):
    return {"doc_id": doc_id, "chunk_id": f"{doc_id}_{index}", "text": text, "score": 1.0}


class EvidenceContextTests(unittest.TestCase):
    def test_prioritizes_resolution_keeps_anchor_order_and_records_provenance(self):
        anchors = [chunk("guide.txt", 0, "Error details"), chunk("other.txt", 1, "Second document")]
        available = [
            chunk("guide.txt", 1, "More symptoms"),
            chunk("guide.txt", 2, "Unrelated detail"),
            chunk("guide.txt", 3, "RESOLVING THE PROBLEM\nUse the reset operation and restart service"),
            chunk("mismatch.txt", 3, "Do not attach this unrelated document"),
        ]

        def fetch(ids):
            self.assertIn("guide.txt_3", ids)
            self.assertNotIn("guide.txt_0", ids)
            return available

        contexts = expand_contexts(anchors, WordTokenizer(), fetch=fetch)
        self.assertEqual([c["chunk_id"] for c in contexts], ["guide.txt_0", "other.txt_1"])
        self.assertEqual(contexts[0]["chunk_ids"], ["guide.txt_0", "guide.txt_1", "guide.txt_3"])
        self.assertIn("guide.txt_3", format_evidence(contexts))
        self.assertIn("reset operation", contexts[0]["text"])
        self.assertEqual(anchors[0]["text"], "Error details")

    def test_budget_retains_both_anchors_and_omits_oversize_neighbor(self):
        anchors = [chunk("guide.txt", 0, "First source"), chunk("guide.txt", 2, "Second source")]
        available = [chunk("guide.txt", 1, "RESOLUTION\nThis text uses more than one token"),
                     chunk("guide.txt", 3, "Short")]
        contexts = expand_contexts(anchors, WordTokenizer(), token_budget=5, fetch=lambda _: available)
        self.assertEqual(contexts[0]["chunk_ids"], ["guide.txt_0"])
        self.assertEqual(contexts[1]["chunk_ids"], ["guide.txt_2", "guide.txt_3"])
        self.assertEqual(sum(len(c["text"].split()) for c in contexts), 5)

    def test_attaches_distant_resolution_chunk_but_skips_distant_non_resolution(self):
        anchors = [chunk("guide.txt", 0, "Symptom log")]
        available = [
            chunk("guide.txt", 10, "More log lines without a resolution heading"),
            chunk("guide.txt", 11, "RESOLVING THE PROBLEM\nDrop and recreate the target database cleanly"),
        ]

        def fetch(ids):
            self.assertIn("guide.txt_11", ids)
            return available

        contexts = expand_contexts(anchors, WordTokenizer(), fetch=fetch)
        self.assertEqual(contexts[0]["chunk_ids"], ["guide.txt_0", "guide.txt_11"])
        self.assertNotIn("guide.txt_10", contexts[0]["chunk_ids"])


if __name__ == "__main__":
    unittest.main()

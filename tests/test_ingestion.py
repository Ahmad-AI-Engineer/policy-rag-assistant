"""Integration checks use real Chroma storage without external model calls."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import chromadb
from chromadb.config import Settings
from chromadb.api.models.Collection import Collection

import ingestion_pipeline as ingest

from ingestion_pipeline import markdown_units, semantic_chunks


class FakeEmbeddings:
    def __init__(self):
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        return [[float(byte + 1) for byte in hashlib.sha256(text.encode()).digest()[:4]] for text in texts]


class IngestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.document = self.folder / "policies.md"
        self.document.write_text(
            "# Test Handbook\n\n> FICTIONAL TEST DATA\n\n"
            "## Leave\n\nAnnual leave is paid. Manager approval is required.\n\n"
            "## Security\n\nUse individual accounts. Never share passwords.\n", encoding="utf-8",
        )
        self.embeddings = FakeEmbeddings()
        for module in (ingest,):
            patcher = patch.object(module, "EMBEDDING_DIMENSIONS", 4)
            patcher.start()
            self.addCleanup(patcher.stop)
        try:
            self.client.delete_collection(ingest.COLLECTION_NAME)
        except chromadb.errors.NotFoundError:
            pass

    def run_ingestion(self):
        return ingest.ingest(self.client, lambda: self.embeddings, self.folder)

    def test_first_ingestion_query_and_repeat_skip(self):
        count = self.run_ingestion()
        collection = ingest.ready_collection(self.client)
        self.assertGreater(count, 0)
        self.assertEqual(collection.count(), count)
        result = collection.query(query_embeddings=[[1., 2., 3., 4.]], n_results=1,
                                  include=["documents", "metadatas", "distances"])
        self.assertTrue(result["documents"][0][0])
        self.assertEqual(result["metadatas"][0][0]["document_notice"], "FICTIONAL TEST DATA")
        calls = self.embeddings.calls
        self.assertEqual(self.run_ingestion(), count)
        self.assertEqual(self.embeddings.calls, calls)

    def test_new_build_reingests_and_local_agent_can_read_collection(self):
        self.run_ingestion()
        calls = self.embeddings.calls
        with patch.object(ingest, "build_id", return_value="new-build"):
            ingest.ready_collection(self.client)
            self.run_ingestion()
            ingest.ready_collection(self.client)
        self.assertGreater(self.embeddings.calls, calls)

    def test_changed_documents_replace_old_chunks_and_keep_one_collection(self):
        self.run_ingestion()
        self.document.write_text("# Replacement\n\nOnly the new travel rule exists.", encoding="utf-8")
        self.run_ingestion()
        result = ingest.ready_collection(self.client).get(include=["documents"])
        self.assertTrue(all("passwords" not in text for text in result["documents"]))
        self.assertEqual(self.client.count_collections(), 1)

    def test_empty_input_preserves_completed_collection(self):
        count = self.run_ingestion()
        self.document.write_text("", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_ingestion()
        self.assertEqual(ingest.ready_collection(self.client).count(), count)

    def test_embedding_failure_preserves_previous_collection(self):
        count = self.run_ingestion()
        self.document.write_text("# Changed\n\nChanged policy.", encoding="utf-8")
        with patch.object(self.embeddings, "embed_documents", side_effect=RuntimeError("provider offline")):
            with self.assertRaises(RuntimeError):
                self.run_ingestion()
        self.assertEqual(ingest.ready_collection(self.client).count(), count)

    def test_upload_failure_blocks_startup_and_retry_recovers(self):
        with patch.object(Collection, "upsert", side_effect=RuntimeError("upload failed")):
            with self.assertRaises(RuntimeError):
                self.run_ingestion()
        with self.assertRaises(RuntimeError):
            ingest.ready_collection(self.client)
        self.run_ingestion()
        ingest.ready_collection(self.client)

    def test_invalid_final_dimensions_do_not_create_collection(self):
        with patch.object(ingest, "EMBEDDING_DIMENSIONS", 8):
            with self.assertRaisesRegex(ValueError, "dimensions"):
                self.run_ingestion()
        with self.assertRaises(chromadb.errors.NotFoundError):
            self.client.get_collection(ingest.COLLECTION_NAME)

    def test_damaged_collection_is_not_skipped(self):
        self.run_ingestion()
        collection = ingest.ready_collection(self.client)
        collection.delete(ids=collection.get()["ids"][:1])
        with self.assertRaises(RuntimeError):
            ingest.ready_collection(self.client)
        calls = self.embeddings.calls
        self.run_ingestion()
        self.assertGreater(self.embeddings.calls, calls)

    def test_unowned_collection_is_not_replaced(self):
        self.client.create_collection(ingest.COLLECTION_NAME, embedding_function=None)
        with self.assertRaisesRegex(RuntimeError, "not owned"):
            self.run_ingestion()


class SemanticChunkingTests(unittest.TestCase):
    def test_semantic_distance_changes_boundaries(self):
        text = "First policy sentence. Second policy sentence. Third topic begins. Fourth topic sentence."
        same = Mock()
        same.embed_documents.return_value = [[1., 0.]] * 4
        different = Mock()
        different.embed_documents.return_value = [[1., 0.], [1., 0.], [0., 1.], [0., 1.]]
        self.assertEqual(len(semantic_chunks(text, same, percentile=50)), 1)
        chunks = semantic_chunks(text, different, percentile=50)
        self.assertEqual(len(chunks), 2)
        self.assertIn("Third topic begins", chunks[1])

    def test_tables_and_subjects_survive_size_splits(self):
        table = "| Type | Days |\n|---|---|\n| Annual | 22 |\n| Sick | 12 |"
        text = "## Leave\n\n" + table + "\n\nApproval is required. Submit a request."
        chunks = semantic_chunks(text, FakeEmbeddings(), max_chars=25)
        self.assertTrue(any(table in chunk for chunk in chunks))
        self.assertTrue(all("Leave" in chunk for chunk in chunks))
        for unit in markdown_units(text):
            self.assertTrue(any(unit.text in chunk for chunk in chunks))

    def test_empty_and_invalid_settings(self):
        self.assertEqual(semantic_chunks("", FakeEmbeddings()), [])
        with self.assertRaises(ValueError):
            semantic_chunks("Policy", FakeEmbeddings(), percentile=101)


class ChromaStartupTests(unittest.TestCase):
    def test_chroma_becomes_ready_only_after_ingestion(self):
        marker = Mock()
        process = Mock()
        process.poll.side_effect = [None, 0]
        process.wait.return_value = 0

        def finish_ingestion(_client):
            marker.touch.assert_not_called()
            return 4

        with patch.object(ingest, "CHROMA_READY_MARKER", marker), patch.object(
            ingest.subprocess, "Popen", return_value=process
        ), patch.object(ingest.signal, "signal"), patch.object(
            ingest.urllib.request, "urlopen"
        ), patch.object(ingest, "create_client"), patch.object(
            ingest, "ingest", side_effect=finish_ingestion
        ):
            self.assertEqual(ingest.start_chroma_and_ingest(), 0)

        marker.touch.assert_called_once_with()
        self.assertEqual(marker.unlink.call_count, 2)

    def test_failed_ingestion_never_marks_chroma_ready(self):
        marker = Mock()
        process = Mock()
        process.poll.return_value = None

        with patch.object(ingest, "CHROMA_READY_MARKER", marker), patch.object(
            ingest.subprocess, "Popen", return_value=process
        ), patch.object(ingest.signal, "signal"), patch.object(
            ingest.urllib.request, "urlopen"
        ), patch.object(ingest, "create_client"), patch.object(
            ingest, "ingest", side_effect=RuntimeError("embedding failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "embedding failed"):
                ingest.start_chroma_and_ingest()

        marker.touch.assert_not_called()
        process.terminate.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()

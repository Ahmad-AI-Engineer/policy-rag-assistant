"""Check the agent-facing search output without contacting model providers."""
import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ingestion_pipeline import OpenAIEmbeddings


class RetrievalTests(unittest.TestCase):
    def test_search_uses_single_collection_and_keeps_complete_policy_and_notice(self):
        client = Mock()
        embeddings = Mock()
        embeddings.embed_query.return_value = [1., 0.]
        long_policy = "| Benefit | Shared cap |\n" + ("Documented condition. " * 100)
        collection = Mock()
        collection.count.return_value = 1
        collection.query.return_value = {
            "ids": [["chunk-1"]],
            "documents": [[long_policy]],
            "metadatas": [[{"title": "Mock handbook", "source": "handbook.md",
                            "document_notice": "FICTIONAL TEST DATA"}]],
            "distances": [[0.25]],
        }
        with patch("ingestion_pipeline.create_client", return_value=client), patch(
            "ingestion_pipeline.create_embeddings", return_value=embeddings
        ), patch("langchain_openai.ChatOpenAI", return_value=Mock()):
            tools = importlib.import_module("tool")
        with patch.object(tools, "client", client), patch.object(
            tools, "embedding_model", embeddings
        ), patch.object(tools, "ready_collection", return_value=collection):
            result = tools.search_company_documents.invoke({"query": "shared benefit cap"})
        self.assertIn(long_policy.strip(), result)
        self.assertIn("FICTIONAL TEST DATA", result)
        self.assertIn("score: 0.750", result)
        self.assertEqual(collection.query.call_args.kwargs["query_embeddings"], [[1., 0.]])
        self.assertEqual(collection.query.call_args.kwargs["n_results"], 1)

    def test_broad_leave_search_includes_documented_summary(self):
        client = Mock()
        embeddings = Mock()
        embeddings.embed_query.return_value = [1., 0.]
        collection = Mock()
        collection.count.return_value = 3
        collection.query.return_value = {
            "ids": [["other"]],
            "documents": [["A general leave note."]],
            "metadatas": [[{"title": "Mock handbook", "document_notice": "FICTIONAL TEST DATA"}]],
            "distances": [[0.1]],
        }
        collection.get.return_value = {
            "ids": ["summary"],
            "documents": ["## Leave summary\n| Annual | 22 days |"],
            "metadatas": [{"title": "Mock handbook", "document_notice": "FICTIONAL TEST DATA"}],
        }
        with patch("ingestion_pipeline.create_client", return_value=client), patch(
            "ingestion_pipeline.create_embeddings", return_value=embeddings
        ), patch("langchain_openai.ChatOpenAI", return_value=Mock()):
            tools = importlib.import_module("tool")
        with patch.object(tools, "client", client), patch.object(
            tools, "embedding_model", embeddings
        ), patch.object(tools, "ready_collection", return_value=collection):
            result = tools.search_company_documents.invoke({"query": "leave policy documentation"})
        self.assertIn("| Annual | 22 days |", result)
        self.assertEqual(collection.get.call_args.kwargs["where_document"], {"$contains": "Leave summary"})


class EmbeddingTests(unittest.TestCase):
    def make_embeddings(self):
        with patch("ingestion_pipeline.OpenAI"):
            return OpenAIEmbeddings("fake", "https://unused.example", "mock", 2, batch_size=2)

    def test_ordering_and_openai_embedding_requests(self):
        embeddings = self.make_embeddings()
        embeddings._client.embeddings.create.side_effect = [
            SimpleNamespace(data=[SimpleNamespace(index=1, embedding=[0., 1.]),
                                  SimpleNamespace(index=0, embedding=[1., 0.])]),
            SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1., 1.])]),
        ]
        self.assertEqual(embeddings.embed_documents(["a", "b"]), [[1., 0.], [0., 1.]])
        self.assertEqual(embeddings.embed_query("q"), [1., 1.])
        calls = embeddings._client.embeddings.create.call_args_list
        self.assertEqual(calls[0].kwargs["model"], "mock")
        self.assertNotIn("extra_body", calls[0].kwargs)
        self.assertEqual(calls[1].kwargs["model"], "mock")

    def test_rejects_incomplete_or_invalid_vectors(self):
        for items in ([], [SimpleNamespace(index=0, embedding=[1.])],
                      [SimpleNamespace(index=0, embedding=[float("nan"), 1.])],
                      [SimpleNamespace(index=0, embedding=[0., 0.])]):
            with self.subTest(items=items):
                embeddings = self.make_embeddings()
                embeddings._client.embeddings.create.return_value = SimpleNamespace(data=items)
                with self.assertRaises(ValueError):
                    embeddings.embed_documents(["a"])


if __name__ == "__main__":
    unittest.main()

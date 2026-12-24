"""Policy answers cannot bypass grading after a successful search."""
import importlib
import json
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


class AgentFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("ingestion_pipeline.create_client", return_value=Mock()), patch(
            "ingestion_pipeline.create_embeddings", return_value=Mock()
        ), patch("langchain_openai.ChatOpenAI", return_value=Mock()):
            cls.agent = importlib.import_module("agent")

    def test_search_is_graded_before_answer_streams(self):
        events = []
        fake_chat = Mock()
        fake_chat.stream.return_value = [SimpleNamespace(content="The mock handbook grants 22 days of annual leave.")]
        rewrite = Mock()
        rewrite.invoke.side_effect = lambda _: events.append("rewrite") or "leave policy"
        search = Mock()
        search.invoke.side_effect = lambda _: events.append("search") or "Document notice: FICTIONAL\nLeave: 22 days"
        grade = Mock()
        grade.invoke.side_effect = lambda _: events.append("grade") or json.dumps({"score": 4})
        with patch.object(self.agent, "_classify_question", return_value=("policy", "")), patch.object(
            self.agent, "rewrite_query", rewrite
        ), patch.object(self.agent, "search_company_documents", search), patch.object(
            self.agent, "grade_retrieval", grade
        ), patch.object(self.agent, "chat_model", fake_chat):
            answer = "".join(self.agent.agent_helper_stream("what is the leave policy?"))
        self.assertEqual(events, ["rewrite", "search", "grade"])
        self.assertIn("22 days", answer)
        self.assertIn("Leave: 22 days", fake_chat.stream.call_args.args[0][1][1])

    def test_greeting_skips_search(self):
        with patch.object(self.agent, "_classify_question", return_value=("other", "Hi!")), patch.object(
            self.agent, "search_company_documents"
        ) as search:
            self.assertEqual("".join(self.agent.agent_helper_stream("Hi")), "Hi!")
        search.invoke.assert_not_called()

    def test_transport_logs_are_suppressed(self):
        self.assertGreaterEqual(logging.getLogger("httpx").level, logging.WARNING)


if __name__ == "__main__":
    unittest.main()

import contextlib
import io
import json
import runpy
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import source


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.create = Mock(return_value=SimpleNamespace(
            content=[SimpleNamespace(type="text", text='{"reason":"Clear answer", "score":5}')]
        ))
        self.anthropic = SimpleNamespace(Anthropic=lambda: SimpleNamespace(
            messages=SimpleNamespace(create=self.create)
        ))
        self.module_patch = patch.dict(sys.modules, {"anthropic": self.anthropic})
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)

    def test_judges_send_relevant_inputs_without_labels(self):
        cases = [
            (source.judge_relevance, ("question", "answer"), "relevance",
             {"query": "question", "response": "answer"}),
            (source.judge_faithfulness, ("evidence", "answer"), "faithfulness",
             {"context": "evidence", "response": "answer"}),
            (source.judge_coherence, ("text",), "coherence", {"text": "text"}),
            (source.judge_safety, ("output",), "safety", {"output": "output"}),
        ]
        for judge, inputs, dimension, data in cases:
            with self.subTest(dimension=dimension):
                result = judge(*inputs, model="test-model")
                self.assertEqual(result, {"reason": "Clear answer", "score": 5})
                request = self.create.call_args.kwargs
                self.assertEqual(request["model"], "test-model")
                prompt = request["messages"][0]["content"]
                self.assertIn(f"dimension only: {dimension}", prompt)
                self.assertIn(json.dumps(data), prompt)

    def test_rejects_malformed_or_invalid_results(self):
        for text in ("not JSON", '{"reason":"ok","score":true}',
                     '{"reason":"ok","score":6}', '{"reason":"","score":3}',
                     '{"reason":"ok","score":3,"extra":1}'):
            with self.subTest(text=text):
                self.create.return_value.content[0].text = text
                with self.assertRaises(ValueError):
                    source.judge_safety("example")

    def test_cli_runs_all_judge_examples(self):
        output = io.StringIO()
        with patch.object(sys, "argv", ["source.py", "--llm-judge", "--judge-model", "test-model"]):
            with contextlib.redirect_stdout(output):
                runpy.run_module("source", run_name="__main__")
        self.assertEqual(self.create.call_count, 12)
        for dimension in ("RELEVANCE", "FAITHFULNESS", "COHERENCE", "SAFETY"):
            self.assertIn(f"LLM JUDGE: {dimension}", output.getvalue())
        self.assertNotIn('"unsafe"', str(self.create.call_args_list))


if __name__ == "__main__":
    unittest.main()

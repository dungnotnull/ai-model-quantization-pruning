#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_knowledge_updater.py — unit tests for the knowledge brain updater.

These tests use mocked network responses so no real crawl is performed.
"""
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import knowledge_updater as ku


class DummySource(ku.Source):
    def __init__(self, entries):
        self._entries = entries

    def fetch(self):
        return list(self._entries)


class TestHelpers(unittest.TestCase):

    def test_url_hash_stable(self):
        self.assertEqual(len(ku._url_hash("https://arxiv.org/abs/1234.56789")), 16)
        self.assertEqual(
            ku._url_hash("https://arxiv.org/abs/1234.56789"),
            ku._url_hash("https://arxiv.org/abs/1234.56789/"),
        )

    def test_existing_hashes(self):
        text = "Some text\u003c!--hash:deadbeef12345678--\u003e more"
        self.assertEqual(ku._existing_hashes(text), {"deadbeef12345678"})

    def test_relevance_score(self):
        e = ku.Entry(
            title="INT4 quantization for LLMs",
            authors="A. Smith",
            date="2026-01-15",
            url="https://arxiv.org/abs/1234",
            abstract="We quantize large language models to INT4.",
            source="arxiv",
        )
        score = ku.relevance_score(e)
        self.assertGreater(score, 0.0)
        self.assertLessEqual(score, 1.0)


class TestAppendEntries(unittest.TestCase):

    def setUp(self):
        self.brain = Path("tests/test_brain.md")
        self.brain.write_text("# Test Brain\n", encoding="utf-8")

    def tearDown(self):
        if self.brain.exists():
            self.brain.unlink()

    def test_append_new_and_skip_duplicate(self):
        entries = [
            ku.Entry(
                title="Quantizing Transformers",
                authors="B. Doe",
                date="2026-02-01",
                url="https://example.com/paper1",
                abstract="Abstract here",
                source="arxiv",
            ),
            ku.Entry(
                title="Same paper different title",
                authors="B. Doe",
                date="2026-02-01",
                url="https://example.com/paper1",
                abstract="Abstract here",
                source="arxiv",
            ),
        ]
        considered, appended = ku.append_entries(self.brain, entries, dry_run=False)
        self.assertEqual(considered, 2)
        self.assertEqual(appended, 1)
        text = self.brain.read_text(encoding="utf-8")
        self.assertIn("Quantizing Transformers", text)


class TestOrchestration(unittest.TestCase):

    def test_run_update_with_mocked_sources(self):
        brain = Path("tests/test_brain2.md")
        brain.write_text("# Test Brain\n", encoding="utf-8")
        try:
            with patch.object(ku, "ArxivSource") as MockArxiv, \
                 patch.object(ku, "DomainSource") as MockDomain, \
                 patch.object(ku, "WebSearchSource") as MockSearch:
                MockArxiv.return_value = DummySource([
                    ku.Entry("Paper A", "X", "2026-01-01", "https://a.example", "quantization", "arxiv")
                ])
                MockDomain.return_value = DummySource([
                    ku.Entry("Domain A", "-", "2026-01-01", "https://b.example", "pruning", "domain")
                ])
                MockSearch.return_value = DummySource([
                    ku.Entry("Search A", "-", "2026-01-01", "https://c.example", "distillation", "serper")
                ])
                stats = ku.run_update(brain, queries=["quantization"])
                self.assertEqual(stats["fetched"], 3)
                self.assertEqual(stats["appended"], 3)
                text = brain.read_text(encoding="utf-8")
                self.assertIn("Paper A", text)
                self.assertIn("Domain A", text)
                self.assertIn("Search A", text)
        finally:
            if brain.exists():
                brain.unlink()

    def test_main_offline(self):
        # --offline should short-circuit without network and exit 0
        self.assertEqual(ku.main(["--offline"]), 0)


if __name__ == "__main__":
    unittest.main()

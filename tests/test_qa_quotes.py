import json
import unittest

from app.llm import LLMError
from app.qa import REFUSAL_ANSWER, parse_model_json
from app.quotes import normalize, quote_in_file, quote_in_source
from tests.helpers import POLICIES, QUESTIONS, ScriptedLLM, ids_containing, load_policies, make_assistant, smart_reply


class QuoteCheckTests(unittest.TestCase):
    def test_every_line_of_every_policy_passes_the_grader_style_check(self):
        for s in load_policies(POLICIES):
            for line in s.lines:
                self.assertTrue(quote_in_file(line, POLICIES, s.doc_id), f"{s.doc_id}#{s.number}: {line}")

    def test_markdown_and_spaces_are_ignored_but_words_are_not(self):
        src = "- Domestic hotels:   maximum **NGN 80,000 per night**."
        self.assertTrue(quote_in_source("Domestic hotels: maximum NGN 80,000 per night.", src))
        self.assertFalse(quote_in_source("Domestic hotels: maximum NGN 90,000 per night.", src))
        self.assertEqual(normalize("## 4.  **Hi** - there"), "4. Hi there")


class ParserTests(unittest.TestCase):
    def test_plain_fenced_and_thinking_replies(self):
        self.assertEqual(parse_model_json('{"a": 1}'), {"a": 1})
        self.assertEqual(parse_model_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse_model_json('<think>hmm {x}</think>\nSure: {"a": 2} done'), {"a": 2})

    def test_garbage_returns_none(self):
        self.assertIsNone(parse_model_json("no json here"))
        self.assertIsNone(parse_model_json("{broken"))
        self.assertIsNone(parse_model_json("[1, 2]"))


class PipelineTests(unittest.TestCase):
    def test_answer_with_verbatim_citations_from_two_documents(self):
        a = make_assistant(ScriptedLLM(smart_reply))
        res = a.ask(QUESTIONS[11])
        self.assertTrue(res["answered"])
        self.assertEqual(list(res), ["question", "answered", "answer", "citations"])
        self.assertEqual(res["question"], QUESTIONS[11])
        self.assertNotIn("[1]", res["answer"])  # stray markers are removed
        docs = {(c["doc_id"], c["section"]) for c in res["citations"]}
        self.assertEqual(docs, {("04_business_travel_policy", "4"), ("05_expense_reimbursement_policy", "3")})
        for c in res["citations"]:
            self.assertTrue(quote_in_file(c["quote"], POLICIES, c["doc_id"]))

    def test_model_says_not_answerable_gives_clean_refusal(self):
        res = make_assistant(ScriptedLLM(smart_reply)).ask(QUESTIONS[13])
        self.assertEqual(res, {"question": QUESTIONS[13], "answered": False,
                               "answer": REFUSAL_ANSWER, "citations": []})

    def test_no_keyword_overlap_refuses_without_calling_the_model(self):
        llm = ScriptedLLM(smart_reply)
        res = make_assistant(llm).ask("zzzz qqqq")
        self.assertFalse(res["answered"])
        self.assertEqual(llm.calls, 0)

    def test_answer_without_valid_evidence_becomes_a_refusal(self):
        for evidence in ([], [999], ["abc"], None):
            reply = json.dumps({"answerable": True, "answer": "Twenty days.", "evidence": evidence})
            res = make_assistant(ScriptedLLM([reply])).ask(QUESTIONS[1])
            self.assertFalse(res["answered"], evidence)
            self.assertEqual(res["citations"], [])

    def test_invented_line_numbers_are_ignored_but_valid_ones_kept(self):
        def reply(messages):
            ok = ids_containing(messages, "Full-time employees receive")
            return json.dumps({"answerable": True, "answer": "20 working days.", "evidence": [999, *ok]})
        res = make_assistant(ScriptedLLM(reply)).ask(QUESTIONS[1])
        self.assertTrue(res["answered"])
        self.assertEqual(len(res["citations"]), 1)
        self.assertEqual(res["citations"][0]["section"], "3")

    def test_string_booleans_and_string_ids_are_tolerated(self):
        def reply(messages):
            ok = ids_containing(messages, "Full-time employees receive")
            return json.dumps({"answerable": "true", "answer": "20 working days.", "evidence": [f"[{ok[0]}]"]})
        self.assertTrue(make_assistant(ScriptedLLM(reply)).ask(QUESTIONS[1])["answered"])

    def test_invalid_json_is_retried_once_then_succeeds(self):
        def good(messages):
            ok = ids_containing(messages, "Full-time employees receive")
            return json.dumps({"answerable": True, "answer": "20 working days.", "evidence": ok})
        llm = ScriptedLLM(lambda m: "Sorry, here you go" if len(m) == 2 else good(m))
        res = make_assistant(llm).ask(QUESTIONS[1])
        self.assertTrue(res["answered"])
        self.assertEqual(llm.calls, 2)

    def test_invalid_json_twice_is_an_error_not_a_refusal(self):
        with self.assertRaises(LLMError):
            make_assistant(ScriptedLLM(["nope", "still nope"])).ask(QUESTIONS[1])

    def test_duplicate_evidence_ids_make_one_citation(self):
        def reply(messages):
            ok = ids_containing(messages, "Full-time employees receive")
            return json.dumps({"answerable": True, "answer": "20 days.", "evidence": ok + ok})
        self.assertEqual(len(make_assistant(ScriptedLLM(reply)).ask(QUESTIONS[1])["citations"]), 1)


if __name__ == "__main__":
    unittest.main()

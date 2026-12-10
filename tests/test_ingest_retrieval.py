import unittest

from tests.helpers import GOLD_LINES, POLICIES, QUESTIONS, load_policies, PolicyRetriever
from app.prompt import render_context
from app.retrieval import stem, tokenize


class IngestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sections = load_policies(POLICIES)

    def test_all_ten_documents_and_48_sections_loaded(self):
        self.assertEqual(len({s.doc_id for s in self.sections}), 10)
        self.assertEqual(len(self.sections), 48)

    def test_section_numbers_titles_and_codes(self):
        s = next(x for x in self.sections if x.doc_id == "04_business_travel_policy" and x.number == "4")
        self.assertEqual(s.heading, "Accommodation")
        self.assertEqual(s.policy_code, "FIN-03")
        self.assertEqual(s.doc_title, "Business Travel Policy")
        self.assertEqual(s.lines[0], "Domestic hotels: maximum **NGN 80,000 per night**.")

    def test_file_number_differs_from_policy_code(self):
        s = next(x for x in self.sections if x.doc_id.startswith("03_"))
        self.assertEqual(s.policy_code, "HR-05")  # file 03 is policy HR-05


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = PolicyRetriever(load_policies(POLICIES), top_docs=3)

    def test_stemming_matches_word_forms(self):
        self.assertEqual(stem("claims"), stem("claim"))
        self.assertEqual(stem("submitted"), stem("submit"))
        self.assertEqual(stem("approval"), stem("approved"))
        self.assertEqual(stem("70,000"), "70,000")

    def test_amounts_stay_one_token(self):
        self.assertIn("70,000", tokenize("hotel NGN 70,000 per night"))
        self.assertNotIn("000", tokenize("hotel NGN 70,000 per night"))

    def test_every_answerable_question_shows_the_model_its_gold_lines(self):
        for qid, needles in GOLD_LINES.items():
            context, _ = render_context(self.retriever.retrieve(QUESTIONS[qid]))
            for needle in needles:
                self.assertIn(needle, context, f"question {qid}: missing gold line {needle!r}")

    def test_unrelated_question_retrieves_nothing(self):
        self.assertEqual(self.retriever.retrieve("zzzz qqqq xxxx"), [])
        self.assertEqual(self.retriever.retrieve("?!"), [])

    def test_returns_at_most_top_docs_documents(self):
        for q in QUESTIONS.values():
            docs = {s.doc_id for s in self.retriever.retrieve(q)}
            self.assertLessEqual(len(docs), 3)


if __name__ == "__main__":
    unittest.main()

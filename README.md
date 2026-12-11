# Company Policy Q\&A Assistant

A small assistant that answers employee questions **only from the company's policy documents**
(leave, travel, expenses, IT, ...), **cites the exact text** it used, and **refuses** instead of
guessing when the documents do not contain the answer. It is exposed as a REST API
(`GET /health`, `POST /ask`) that follows the supplied API contract.

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\\\Scripts\\\\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
# edit .env: set LLM\\\_BASE\\\_URL, LLM\\\_API\\\_KEY and LLM\\\_MODEL (see "Choosing a model" below)
python -m app                      # listens on http://localhost:8000 (set PORT to change)
```

Try it from another terminal:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \\\\
     -d '{"question": "How much paternity leave do I get?"}'
```

Check that the service follows the contract (health, error cases, verbatim quotes):

```bash
python scripts/contract\\\_check.py
```


## System Architecture

The Company Policy Q&A Assistant uses Retrieval-Augmented Generation (RAG) to answer employee questions using approved company policy documents.

```mermaid
flowchart TD
    A[Employee Question] --> B[FastAPI POST /ask]
    B --> C[BM25 Retrieval]
    D[Company Policy Documents] --> C
    C --> E[Top 3 Relevant Documents]
    E --> F[Groq LLM]
    F --> G[Evidence References]
    G --> H[Evidence Validation]
    H --> I[Answer with Citations]
    H --> J[Refusal if Evidence Is Insufficient]
```


### Choosing a model

The assistant calls any **OpenAI-compatible** chat endpoint, configured with three environment
variables. `.env.example` has ready-made blocks for a hosted free tier (Groq), a local model
(Ollama, no key needed) and Gemini. Model names change over time, so pick a current one from
your provider's model list. Nothing else in the code depends on the provider.

**No secret is stored in this repository**: the key is read from the environment, `.env` is
git-ignored, and `.env.example` contains only placeholders.

## API

|Endpoint|Description|
|-|-|
|`GET /health`|`200 {"status": "ok"}`|
|`POST /ask`|Body `{"question": "..."}` (1-1000 characters). Returns `question`, `answered`, `answer`, `citations\\\[]` (`doc\\\_id`, `section`, `quote`).|

Errors always have the shape `{"error": "..."}`: `422` for a missing, empty or too long question
or a body that is not valid JSON, `500` if the model provider fails. A failure is never disguised as a
refusal. Example refusal:

```json
{"question": "Can I bring my dog to the office?", "answered": false,
 "answer": "The policy documents do not contain information about this.", "citations": \\\[]}
```

Configuration (all optional except the three `LLM\\\_\\\*` values): `PORT` (8000), `TOP\\\_DOCS` (3),
`LLM\\\_TIMEOUT` (25 s per model call), `REQUEST\\\_BUDGET` (55 s per request, the contract allows 60).

## How it works

```
question
   |
   v
1. RETRIEVE   BM25 keyword scoring ranks every policy SECTION; the 3 best DOCUMENTS are selected
   |          and handed over as complete sections (no keyword overlap at all -> refuse, no model call)
   v
2. ASK        the model sees the sections as numbered lines  \\\[1] ... \\\[2] ...  and must return JSON:
   |          { answerable, answer, evidence: \\\[line numbers] }   (rules: use only these lines, refuse if
   |          the specific fact is not stated, do the arithmetic, list the lines you relied on)
   v
3. VALIDATE   unknown line numbers are dropped; "answerable" with no valid evidence -> refusal
   |
   v
4. CITE       the code (not the model) copies the exact text of each evidence line from the policy
              file, with its doc\\\_id and section number
```

### Design decisions

* **The model points, the code quotes.** Models paraphrase, and the contract requires every quote to
appear word for word in the source. So the model only returns line numbers and the code copies
the text. A citation can therefore never be invented or altered (`tests/test\\\_qa\\\_quotes.py` checks
this for every line of every policy).
* **Two layers of refusal.** (1) If the question shares no keyword with any policy, refuse without
calling the model. (2) Otherwise the prompt says that "same topic" is not enough: the specific fact must
be stated. An answer that comes back without a checkable citation is turned into a refusal too.
* **Retrieve whole documents, not isolated sections ("small-to-big").** Section-only retrieval missed
the answer to a two-policy question (hotel limit in the travel policy, approval rules in the expense
policy), because a keyword search ranks "claim" far above "approve". Ranking the documents and
giving the model the best three, in full, fixed that; the corpus is small enough for this to be cheap.
* **BM25 instead of embeddings.** With 48 short sections, keyword scoring is accurate enough, needs
no model download or extra API, and each score can be explained. It is the first thing I would
replace (see limitations).
* **Provider-agnostic.** One OpenAI-compatible client, so the grader or reader can plug in any
provider or a local model by changing three variables.
* **Errors are errors.** A provider failure returns `500`, not `200` with `answered: false`.

## Tests

```bash
python -m unittest discover -s tests -t .      # or: pytest
```

The tests run without any API key. They cover ingestion, retrieval (the lines needed for each of the
12 answerable questions must reach the model), the pipeline with a scripted model, the contract's
validation and error cases, the model client against a fake provider (retry, timeout, auth error) and, if
FastAPI is installed, the real HTTP layer. They test the plumbing, not the quality of a real model:
that is what the evaluation below measures.

## Evaluation on the 15 test questions

```bash
python -m app                       # terminal 1
python scripts/run\\\_eval.py          # terminal 2: writes results.csv
```

`results.csv` follows the contract's columns. The script *suggests* an `outcome` by comparing each
answer with `data/answer\\\_key.json` (a key I wrote from the policies); every answer was then read
and the outcomes corrected by hand. `python scripts/run\\\_eval.py --summary-only` recounts the file.

## Known limitations

* **Keyword retrieval does not understand meaning.** Paraphrases that share no words with the
policy ("rollover" for "carry over") can be missed. Dense embeddings, or hybrid BM25 + embeddings,
would fix this.
* **Whole-document retrieval does not scale.** Giving the model three full documents works for ten
short policies; for a large corpus it needs section-level retrieval plus a re-ranker.
* **Refusals depend on the model.** Questions that are near a topic but not covered ("pension"
next to "salary") rely on the model obeying the prompt; a weaker model may guess. A second
verification call ("does this evidence really support this answer?") would be safer.
* **Citations are line-level and reliable; the answer sentence is not machine-verified.** The model
can still draw a wrong conclusion from a correct line (arithmetic, combining two rules).
* **No conversation memory**: every question is answered on its own. English only.
* The parser expects the policy format `## N. Heading`. Free-tier providers rate-limit requests
(the evaluation script waits 2 s between questions).

## Results

Evaluation completed on **10 December 2026**, using Groq with the
`openai/gpt-oss-20b` model.

**Correct answers: 12 / 12 | Correct refusals: 3 / 3 | Failures: 0**

All 15 evaluation questions received the expected outcomes after manual
review of the generated answers and citations.

* All 12 answerable questions were answered correctly.
* All 3 unsupported questions were correctly refused.
* Multi-document questions successfully combined evidence from relevant
policy documents.
* All returned citations referenced the relevant policy documents and sections.

The initial evaluation encountered two temporary provider rate-limit errors
(HTTP 429). The evaluation was rerun with a 10-second delay between
questions and completed successfully without provider errors.

See `results.csv` for individual questions, answers, citations and outcomes.



# Company Policy Q&A Assistant — Technical Notes

## 1. Project Overview

The Company Policy Q&A Assistant is a Retrieval-Augmented Generation (RAG) application that answers employee questions using a collection of company policy documents.

The system is designed to provide accurate, evidence-based answers while avoiding unsupported assumptions. Each supported answer includes citations pointing to the relevant policy document and section.

## 2. Technical Approach

The application uses FastAPI to expose a REST API and Groq as its language model provider.

Policy documents are divided into sections and indexed using BM25 keyword retrieval. When a question is submitted, the system retrieves the three most relevant policy documents and provides their content to the language model as evidence.

The model identifies relevant evidence lines. The application then validates those references and extracts exact quotations from the original policy documents before constructing the final response.

This approach helps prevent fabricated citations and keeps answers grounded in the supplied documents.

## 3. Handling Unsupported Questions

The assistant is designed to refuse questions that cannot be answered using the available policy documents.

For example, questions about policies that are not covered in the document collection should receive an explicit response indicating that the information is unavailable.

Unsupported answers do not receive fabricated citations.

## 4. Evaluation Results

The system was evaluated against 15 supplied test questions on 10 December 2026 using Groq's `openai/gpt-oss-20b` model.

- Correct answers: 12/12
- Correct refusals: 3/3
- Failures: 0

All generated answers and citations were manually reviewed against the expected outcomes.

The initial evaluation encountered two temporary HTTP 429 rate-limit errors. The evaluation was rerun with a 10-second delay between questions and completed successfully.

## 5. Known Limitations

- BM25 relies on keyword matching and may miss relevant information expressed using significantly different wording.
- Retrieval quality depends on the completeness and organization of the supplied policy documents.
- The application depends on an external language model provider and can encounter temporary rate limits.
- Evaluation was performed using 15 supplied questions, so broader testing is needed before production use.

## 6. Future Improvements

Potential improvements include:

- Hybrid retrieval combining BM25 and semantic embeddings.
- Adding a reranking stage to improve evidence selection.
- Expanding the evaluation dataset with more paraphrased and difficult questions.
- Implementing automatic retries and exponential backoff for provider rate limits.
- Adding authentication, monitoring and production deployment safeguards.

## 7. Conclusion

The project demonstrates a working policy question-answering system that combines document retrieval, language model generation, citation validation and refusal handling.

The evaluation results indicate that the implementation successfully answered all supplied answerable questions and correctly refused all unsupported questions.
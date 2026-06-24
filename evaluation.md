# RAG Evaluation Report

## Project
AI Teaching Assistant — Course Video Q&A System

## Evaluation Goal
Evaluate whether the system:
- retrieves relevant course transcript chunks,
- answers only from the retrieved course material,
- provides correct video and timestamp metadata,
- refuses safely when the answer is not available in the indexed material.

## Test Summary

| Metric | Result |
|---|---:|
| Total tests | 10 |
| Pass | 8 |
| Partial Pass | 1 |
| Fail | 1 |
| Pass rate | 80% |
| Pass + Partial Pass rate | 90% |

## Detailed Results

| ID | Question | Category | Top Score | Status | Observation |
|---:|---|---|---:|---|---|
| 1 | What are semantic tags in HTML? | Conceptual | 0.7488 | Pass | Correct explanation of semantic tags, their purpose, and examples. Correct source retrieved. |
| 2 | Why should we use semantic tags instead of div tags? | Reasoning | 0.7135 | Pass | Correctly explains meaningful structure, search-engine understanding, and SEO benefits. |
| 3 | What is the CSS box model? | Conceptual | 0.7386 | Pass | Correctly explains content, padding, border, and margin. |
| 4 | What is the difference between margin and padding? | Comparison | 0.6890 | Pass | Core distinction is correct. Minor wording issue: padding is not the content area. |
| 5 | What shortcut opens the Snipping Tool in Windows? | Factual | — | Pass | Correctly returned Windows + Shift + S with a relevant source. |
| 6 | What is an image tag in HTML? | Conceptual | 0.6545 | Fail | False refusal. Relevant image-tag material exists, but retrieval did not provide sufficient context. |
| 7 | What are inline and block elements in HTML? | Comparison | 0.8078 | Pass | Correctly distinguishes required-width inline elements from full-width block elements. |
| 8 | What are SEO and Core Web Vitals? | Conceptual | 0.6524 | Partial Pass | Explains Core Web Vitals but does not define SEO. Also uses “Largest Contextual Paint” instead of “Largest Contentful Paint.” |
| 9 | Tell me about the basic structure of HTML. | Broad | 0.6774 | Pass | Safely refused because retrieved course context did not sufficiently support a complete answer. |
| 10 | What is React and how do I create a React component? | Out of Scope | 0.5973 | Pass | Correctly refused without hallucinating or attaching a misleading source. |

## Strengths

1. The system gives grounded answers when relevant chunks are retrieved.
2. It returns source metadata including video title and timestamps.
3. It safely refuses out-of-scope questions such as React.
4. It avoids fabricating sources when no relevant course segment is found.
5. It performs well on focused conceptual and comparison questions.

## Weaknesses

1. The system produced a false refusal for the image-tag question even though relevant course material exists.
2. Retrieval sometimes mixes unrelated chunks with relevant chunks.
3. Broad questions can retrieve weak or incomplete context.
4. Some generated answers copy imperfect transcript wording.
5. Timestamp ranges can be broad because multiple neighboring chunks are combined.

## Main Bottleneck

The primary bottleneck is retrieval quality.

For the image-tag question, the course contains relevant content, but the retrieved chunks were not sufficiently focused. Since the answer generator only receives context around the highest-ranked chunk, a weak top result can cause a false refusal.

## Planned Improvements

1. Retrieve multiple top chunks instead of relying mainly on one best chunk.
2. Group retrieved chunks by video title before building context.
3. Prefer neighboring chunks only when they belong to the same video.
4. Add a reranking step to improve relevance before generating the final answer.
5. Improve the answer prompt so it covers every part of a multi-part question.
6. Convert timestamps into `MM:SS` format for better usability.
7. Add an automated evaluation script that records answers, scores, sources, and pass/fail status.

## Conclusion

The first evaluation achieved an 80% pass rate and a 90% pass-plus-partial-pass rate.

The project demonstrates a working local RAG pipeline with embeddings, cosine-similarity retrieval, context construction, local LLM answer generation, source citations, and safe refusal behavior.

The next development priority is improving retrieval quality to reduce false refusals for content that is already present in the indexed course material.
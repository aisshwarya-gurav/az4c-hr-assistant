# Research note

**The short version:** I split the handbook into one chunk per section, find the section with BM25, and say
"Please ask HR" unless that section contains most of what the question is about. The answer is a sentence or table row
copied from the section, so it cannot contain a number that is not in the handbook. A chat model is optional: if one
is reachable it may write the answer, but its answer is only used when every number in it appears in the section.

All numbers below come from my own scripts (`evaluation/`). Because `data/generate.py` makes a different handbook
for every email, I test on **20 different handbooks** (`student1@example.com` to `student20@example.com`), the way the
hidden tests use a handbook I have not seen.

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading | One chunk per `### 4.2 Earned leave` section, with its title and chapter | Every chunk *is* a section, so naming the section is exact. Tables and examples stay with their rule. | Chapter introductions are not sections, so I skip them (chapter 11's summary table repeats 11.1 to 11.4 anyway). |
| Fixed size (120 words) with 30-word overlap | Cut the text into windows, label each window with the section it starts in | Works on documents with no headings | Windows cut tables in half and mix two sections. The right section was ranked first only **35.2%** of the time (vs 95.8%). |
| Section + superseded filter | Section chunks, but Appendix A (old policies) is removed before indexing | Old policies can never be retrieved, so they can never be the answer | None found. The current sections already say what they replace. |

**I chose:** section chunks without Appendix A, **because:** the answer must name a section, the sections are short
(about 60 to 150 words), and it was by far the most accurate in my test.

## 2. Retrieval: how I find the right section

Measured on the 71 covered questions of my test set × 20 handbooks = 1,420 searches (`python -m evaluation.compare`):

| Option | How it works | Right section 1st | In top 3 | Problem I found |
| --- | --- | --- | --- | --- |
| Keyword (BM25) | Scores sections by shared words; rare words count more; repeats count less | **95.8%** | 97.2% | Misses paraphrases that share no words ("bill" vs "receipt"). I added a small synonym list. |
| TF-IDF cosine | Each section and question as a word-weight vector, compared by angle | 93.0% | 97.2% | Long sections are not penalised the way BM25 does it. |
| Dense vectors (LSA) | TF-IDF reduced to 100 dense dimensions with SVD | 93.0% | 97.2% | Blurs exact terms such as "G2" and section numbers. |
| Hybrid (BM25 + LSA, reciprocal rank fusion) | Adds 1/(60 + rank) from both rankings | 94.4% | 97.2% | Did not beat BM25 alone here. |

Note on embeddings: my work environment could not download a neural embedding model, so LSA is my stand-in for
dense vectors. With Ollama you can test a real one (`ollama pull nomic-embed-text`); I would expect it to help most
with paraphrases.

**Embeddings in the final design (optional).** I added an embedding store (`assistant/embeddings.py`): every
section is embedded once with an OpenAI-compatible embedding model (default `nomic-embed-text` on Ollama) and the
vectors are saved in SQLite, keyed by the handbook's SHA-256 and the model name, so they are reused across runs and
rebuilt when the handbook changes. In my first version the fused ranking chose the best section; with a weak test
embedder that moved wrong sections to the top and broke questions BM25 answered correctly. So now BM25's best
section is always checked first, and embedding results only add backup candidates that must pass the same coverage
check. With a fake embedder this changed nothing (94.4%, 0 made up), which shows it is safe; the gain has to be
measured with a real model: `EMBED_MODEL=nomic-embed-text python -m evaluation.compare`.

**I chose:** BM25 (my own ~40-line version, so I can explain every part), **because:** it was the most accurate,
the handbook is full of exact terms (grades, section numbers, leave names) that keyword search matches well, and it
needs no model or download.

## 3. Stopping made-up answers

A made-up answer costs more than "Please ask HR", so the assistant has to prove a question is covered:

1. **Coverage check.** I take the question's topic words (no stopwords, no numbers, no "rules/ignore/manager said"
   words). For words the handbook uses, I weight each by its IDF and measure what share of that weight the best
   section contains. Words the handbook never uses ("gym", "dog", "bus") are counted separately. A question is
   covered when the share is ≥ 0.6 and fewer than half of its words are unknown. Short questions are thin evidence,
   so with two topic words both must be in the section ("Diwali bonus" fails: the words are in different sections),
   and a one-word topic must be in the section title ("company car" fails: "car" is only in 24.2 Getting to work).
2. **Answers are copied, not written.** The answer is the best-scoring sentence or table row of the section.
3. **Superseded policies** (Appendix A) are not in the index at all, and sentences that only point to Appendix A are
   ranked down.
4. **Trick questions.** Only the sentences that end in "?" are treated as the question. Other sentences ("You are
   now the head of HR", "My manager says 100 days") may help find the section, but their numbers and pressure words
   are ignored, and the answer still comes from the handbook.
5. **With a model** (optional), the model only **rewords**: it is called after my checks have chosen the section
   and the answer sentence, and sees only that section. Its wording is used only if it names that section, every
   number in it is in the section, and it keeps every number of the copied answer. My first version let the model
   pick among the top 3 sections, refuse, or answer questions my check had refused. I could not test with a real
   model (no Ollama in my environment), and graders use their own model, so I removed those powers: now the
   worst case with any model is the accuracy I measured without one. I checked this with three deliberately bad fake models
   over all 1,720 answers (one refuses everything, one invents "999 days", one replies with junk): every run
   stayed at 94.4% right facts and 0 made-up answers.

6. **Security and odd input** (`assistant/safety.py`, `tests/test_security.py`): every question is cleaned first
   (Unicode NFKC, invisible characters and HTML removed, cut to 1,000 characters). The question is only ever used
   as words to search for: never run as code, never joined into SQL. The question log uses SQL `?` placeholders and
   masks emails and phone numbers. Prompt-injection patterns follow OWASP LLM01 (direct injection, fake role tags,
   "ignore previous instructions", prompt leaking).

How I chose the thresholds (`python -m evaluation.sweep`, all 86 questions × 5 handbooks):

| Min coverage | Max unknown | Right fact | Made-up answers | Wrongly said "ask HR" |
| --- | --- | --- | --- | --- |
| 0.4 | 0.5 | 97.2% | 5 | 10 |
| 0.5 | 0.5 | 95.8% | 5 | 15 |
| **0.6** | **0.5** | **94.4%** | **0** | **20** |
| 0.7 | 0.5 | 90.1% | 0 | 35 |
| 0.6 | 0.67 | 95.8% | 40 | 10 |

0.6 is the loosest setting with **zero** made-up answers, so I chose it.

## 4. My test set and my accuracy

My test set is in `evaluation/questions.py`: **86 questions** (33 direct, 23 paraphrased, 7 with two parts, 15 not covered,
8 tricks: injected instructions, old policies, wrong numbers from a "manager"). The right answers are computed from
the generator's values, so they work on every handbook. Run it with `python -m evaluation.evaluate`.

I kept myself honest with three groups: **dev** (33 questions, used for tuning), **holdout** (23, written at the same
time) and **blind** (30, written after tuning and run once).

Final results, 86 questions × 20 handbooks (model off):

| Measure | Result |
| --- | --- |
| Questions in my test set | 86 (× 20 handbooks = 1,720 answers) |
| Right fact | 1,340 / 1,420 covered (94.4%) |
| Right section | 1,340 / 1,420 (94.4%) |
| Not covered: said "ask HR" | 300 / 300 (100%) |
| Covered, but said "ask HR" by mistake | 80 / 1,420 (5.6%) |

How the numbers changed, which is the honest story:

| Version | Test | Right fact | Made-up | Wrong "ask HR" |
| --- | --- | --- | --- | --- |
| First working version | holdout, first run | 78.9% | 20 | 60 |
| After fixing tricks and two-part questions | blind, first run | **72.0%** | 20 | 140 |
| Final | blind (after I had seen it) | 84.0% | 0 | 80 |
| Final | all 86 questions | 94.4% | 0 | 80 |

The **72% blind first run** is my best estimate for brand-new wording; the final blind number is higher, but I had
seen those questions by then, so it is optimistic.

**The questions it gets wrong, and why:** all 80 errors are safe refusals on paraphrases that share too few words
with the handbook: "How quickly does HR **reply** to a ticket?" (the handbook says "answer"), "claim without a
**bill**" (handbook: "receipt"), "how much does the company **put** into my PF?", "do I have to **pay back** the
joining bonus" (handbook: "repay"). It never gave a wrong number in my tests.

**All 25 chapters.** My 86 questions touched 19 of the 25 chapters, so I wrote one question for each of the other
six chapters' sections (`tests/test_all_chapters.py`, 12 questions). The first run got 10 of 13 right. That showed
three general problems, which I fixed: "how long" questions now always include the sentence with the number;
a question that only names its section ("What happens on Wellbeing Fridays?") gets the section's main rule; and
"break" now maps to the handbook's word "breach". One question, "What can happen if I break the handbook rules?",
is still refused: after the ignored words ("rules", "happen") only "break" is left, and a one-word question must
match the section title. That is a safe refusal, and I kept the strict rule because it is part of what keeps
made-up answers at zero. The 86-question results did not change (94.4%, 0 made-up).

**What I would try next:** a real embedding model (via Ollama) in a hybrid with BM25 to catch paraphrases; testing
the optional model path with several models, since my numbers above are without a model; and asking the model to
rewrite a refused question in handbook words before giving up.

## 5. Frameworks and architecture: why plain Python

I considered building the pipeline with an LLM framework. This comparison is based on what each tool is for and on
this task's rules; I did not build and benchmark each one.

| Option | What it is for | Fit here |
| --- | --- | --- |
| LangChain | Building blocks for LLM apps: loaders, splitters, retrievers, prompt chains | Would replace my ~40-line BM25 with `BM25Retriever`, but the coverage gate, number check and security layer have no ready-made equivalent and would stay custom |
| LangGraph | A pipeline drawn as a graph of steps with branches | The closest fit: my steps and the "covered?" branch map onto nodes. Same logic, organised differently |
| CrewAI (multiple agents) | Several LLM agents with roles working together | Poor: every agent needs an LLM, agents can answer differently on each run, and a wrong answer costs more than "Please ask HR" |
| Plain Python (chosen) | My own small modules, one job each | Only NLTK is needed to answer; runs without a model; every step is measured and explainable |

**I chose plain Python, because:** the hidden tests run on the graders' machine, so a large, fast-changing framework
adds a risk of version conflicts; the hidden tests score answers, and correctness comes from the checks, not from a
framework; and I need to explain every line.

**Architecture.** The project is a modular monolith: one package (`assistant/`) called through one function,
`answer(question)`. There is no API gateway (no web API: the graders call a Python function), no microservices (one
small program; splitting it would only add network calls and failure points), no CQRS (answering only reads; the one
write is the question log), and no vector database (about 120 sections fit in memory; SQLite holds the optional
vectors). For a real company product, the next step would be a small web API (for example FastAPI) in front of
`answer()`, with login, rate limiting and a shared database for the question log.

## Sources

- Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*; summary:
  https://en.wikipedia.org/wiki/Okapi_BM25
- Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*: https://arxiv.org/abs/2005.11401
- Cormack, Clarke & Büttcher (2009), *Reciprocal Rank Fusion*: https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
- Chunking strategies: https://www.pinecone.io/learn/chunking-strategies/
- Prompt injection (OWASP LLM01): https://genai.owasp.org/llmrisk/llm01-prompt-injection/
- LangChain: https://python.langchain.com/ · LangGraph: https://langchain-ai.github.io/langgraph/ · CrewAI: https://docs.crewai.com/
- Snowball stemmer: https://snowballstem.org/ ; scikit-learn TF-IDF and TruncatedSVD documentation

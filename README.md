# AZ4C Campus Assignment, Level 4: HR policy assistant

Welcome. This is the level 4 problem in AZ4C's campus drive. It should take **about 15 to 20 hours**, and you have
**4 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. A free local
model (Ollama) is optional.

Level 4 is hard on purpose. **An unfinished solution with clear reasoning can score more than a finished level 1.**
If you run out of time, stop, and write down what works, what doesn't, and what you would do next.

> **Keep the `assistant` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business problem

Tarangini Softworks (a made-up company) has 1,200 employees and a long employee handbook: 25 chapters, over 100
numbered sections, tables and appendices. Every day HR answers
the same questions: "How many leaves do I have?", "Can I work from home on Friday?", "What is the hotel limit in
Pune?". The answers are all in the handbook, but nobody reads it.

HR wants an assistant that:

1. answers **only from the handbook**, never from general knowledge;
2. says **which section** the answer comes from (for example "4.2 Earned leave"), so people can check it;
3. replies **"Please ask HR"** when the handbook doesn't cover the question, instead of guessing.

A wrong answer here is worse than no answer: an employee who is told the wrong notice period can lose money.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/handbook.md` and `data/sample_qa.json`. Every student's handbook has
different numbers, so please use the email your invitation was sent to.

Read the handbook before you write code. Look for the tricky parts: an old policy replaced by a new one, exceptions,
tables, sections that look alike, worked examples.

## Step 1: research first (RESEARCH.md)

Before you build, find out how this is usually done, and fill in `RESEARCH.md` (one page). Compare at least:

- **Chunking:** how to split a long document (by heading, by fixed size, with overlap...). What goes wrong with each?
- **Retrieval:** keyword search (for example BM25), vector search (embeddings), and hybrid (both). Which fits a
  handbook full of numbers and section names?
- **Stopping made-up answers:** how does your assistant know when the handbook doesn't answer the question?
- **Your test set:** write **at least 20 questions** with the right answer and section (include some the handbook
  does not cover, and some phrased differently from the handbook). Report your own accuracy on them.

## Step 2: build the assistant

Write `answer(question)` in `assistant/qa.py`. Its docstring is the contract:

```python
answer("How many earned leaves do I get?")
# {"answer": "You get 18 days of earned leave a year.", "section": "4.2 Earned leave"}

answer("Does the company pay for my gym?")
# {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
```

You choose the method. Some options:

- **No model:** keyword retrieval plus rules to pull out the right sentence. Free, fast, and you can explain every
  answer.
- **With a model:** retrieve the right sections, then ask a model to answer from them only. `assistant/llm.py` calls
  any OpenAI-compatible endpoint (Ollama on your laptop is free; Azure for Students also works). Read its docstring.

You may use any library (list it in `requirements.txt`). Two rules:

- Always read the handbook with `load_handbook()`: we test on a handbook you have not seen (same sections, different
  numbers), so answers typed into your code will be wrong.
- We test with **our own model settings** (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`), so don't hard-code yours, and
  never commit an API key.

## Deliverables

1. A **public GitHub repository** with your code, your own tests in `tests/`, and this README with your notes below.
2. `RESEARCH.md`, filled in.
3. A **video of at most 5 minutes** (screen and voice): run your assistant on a few questions, including one it
   should refuse, and explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google
   Drive.

## How we score (100 points, plus a level 4 bonus of 15)

| Part | Points |
| --- | --- |
| Hidden tests: 30 questions on a handbook you haven't seen (right fact, right section, "ask HR" when it isn't there) | 50 |
| RESEARCH.md: what you compared, what you chose and why, your accuracy on your own test set | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README notes and an honest AI-use note | 5 |

In the hidden tests, **a made-up answer to a question the handbook doesn't cover costs you points**; "Please ask HR"
does not. Some questions are phrased differently from the handbook, some have two parts, and some try to trick the
assistant.

## Rules

- Your own work. AI tools (ChatGPT, Copilot, others) are allowed: say how you used them in your notes. Be honest: it
  counts, and you must be able to explain your code in the video.
- Don't edit the generated data files. Don't commit API keys.

## Submit

Push your work to a public GitHub repository, then use the submit link in your invitation email to send us the
repository link and the video link before the deadline.

## Your notes

### How to run it

```bash
python data/generate.py --me your.email@example.com    # your own handbook
pip install -r requirements.txt                          # pytest, nltk (the stemmer); scikit-learn + numpy only for evaluation/compare.py
python ask.py "How many earned leaves do I get?"         # or just: python ask.py
python report.py                                         # questions the handbook couldn't answer + attack attempts
python -m pytest                                         # sample tests + my tests (115)
python -m evaluation.evaluate                            # my 86 questions on 20 generated handbooks
python -m evaluation.compare                             # chunking and retrieval comparison (RESEARCH.md)
python -m evaluation.sweep                               # "ask HR" threshold comparison (RESEARCH.md)
```

**Embeddings (optional).** `ollama pull nomic-embed-text`, then `EMBED_MODEL=nomic-embed-text python ask.py`.
Each section is embedded once and stored in `data/embeddings.db` (SQLite, keyed by the handbook's SHA-256 and the
model), so later runs only embed the question. BM25's best section is always checked first; embedding results are
fused in (reciprocal rank fusion) as backup candidates, tried only when BM25's pick fails the coverage check. If
the embedding model can't be reached, BM25 alone is used.

No model is needed. If an OpenAI-compatible model is reachable (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, see
`assistant/llm.py`), it rewords answers that the assistant has already found and checked. It can't refuse,
answer an uncovered question, or add or drop a number, so any model can only improve the wording.
`ASSISTANT_USE_LLM=0` turns it off.

### Diagrams

How one question is answered:

```mermaid
flowchart LR
    U(["Employee<br/>asks a question"])
    HB[("Handbook<br/>split into sections")]
    S["Clean the question<br/>ignore tricks"]
    R["Find the best section<br/>BM25 search"]
    C{"Does the section<br/>cover the question?"}
    H["Please ask HR"]
    P["Copy the answer<br/>from that section"]
    O(["Answer + section<br/>e.g. 15 days · 4.2"])
    L[("Question log<br/>for HR")]

    U --> S --> R --> C
    HB --> R
    C -- yes --> P --> O
    C -- no --> H
    O --> L
    H --> L

    classDef check fill:#E6F1FB,stroke:#185FA5,stroke-width:2px,color:#0C447C
    classDef good fill:#EAF3DE,stroke:#3B6D11,color:#27500A
    classDef refuse fill:#FAEEDA,stroke:#854F0B,color:#633806
    classDef person fill:#EEEDFE,stroke:#534AB7,color:#26215C
    class C check
    class O good
    class H refuse
    class U person
```

System design (components, data stores and optional services):

```mermaid
flowchart LR
    subgraph CLIENTS["Clients"]
        EMP["Employee<br/>asks in the terminal"]
        GRD["Graders' tests<br/>30 hidden questions"]
        HRT["HR team<br/>reads the report"]
    end

    subgraph IFACE["Interface"]
        ASK["ask.py<br/>interactive prompt"]
        API["answer(question)<br/>qa.py · single entry point<br/>returns {answer, section}"]
        REP["report.py<br/>unanswered questions<br/>attack attempts"]
    end

    subgraph CORE["Core services · assistant/ package"]
        SAF["1 · Safety layer<br/>safety.py · guard.py<br/>clean input, ignore injections"]
        RET["2 · Retriever<br/>retrieval.py · embeddings.py<br/>BM25 + optional vectors, RRF"]
        GAT{{"3 · Check 1: coverage gate<br/>guard.py · ≥ 60% of the topic<br/>no → Please ask HR"}}
        EXT["4 · Answer extractor<br/>extract.py<br/>copies best sentence or row"]
        CHK{{"5 · Check 2: LLM + numbers<br/>llm_answer.py · llm.py<br/>reword only if numbers match"}}
        LOG["6 · Logger<br/>query_log.py<br/>masks emails and phones"]
    end

    subgraph DATA["Data stores and external services"]
        IDX[("handbook.md → BM25 index<br/>source of truth, indexed once<br/>in memory")]
        VEC[("embeddings.db<br/>SQLite · optional<br/>keyed by SHA-256")]
        LLM["LLM endpoint · optional<br/>graders' model or<br/>Ollama llama3.2"]
        QDB[("questions.db<br/>SQLite · parameterised SQL")]
    end

    EMP --> ASK
    GRD --> API
    HRT --> REP
    ASK --> API

    API --> SAF
    API --> RET
    API --> GAT
    API --> EXT
    API --> CHK
    API --> LOG

    RET --> IDX
    RET -.-> VEC
    CHK -. "if a model is set" .-> LLM
    LOG --> QDB
    REP -- "reads" --> QDB

    classDef client fill:#EEEDFE,stroke:#534AB7,color:#26215C
    classDef core fill:#FFFFFF,stroke:#5F5E5A,color:#2C2C2A
    classDef check fill:#E6F1FB,stroke:#185FA5,stroke-width:2px,color:#0C447C
    classDef store fill:#EAF3DE,stroke:#3B6D11,color:#27500A
    classDef optional fill:#F1EFE8,stroke:#888780,stroke-dasharray:5 4,color:#444441
    class EMP,GRD,HRT client
    class ASK,REP,SAF,RET,EXT,LOG core
    class API,GAT,CHK check
    class IDX,QDB store
    class VEC,LLM optional
```

### How it works

| File | What it does |
| --- | --- |
| `assistant/handbook.py` | Splits the handbook into one chunk per numbered section; leaves out Appendix A (superseded) |
| `assistant/text.py` | Words, stemming (Snowball), numbers without commas, a small synonym list |
| `assistant/retrieval.py` | BM25 search over the sections |
| `assistant/guard.py` | The "Please ask HR" decision (coverage check), two-part questions, ignoring instructions in questions |
| `assistant/extract.py` | Picks the best sentence or table row of the section as the answer |
| `assistant/llm_answer.py` | Optional model answer, used only if every number in it is in the section |
| `assistant/qa.py` | `answer()`: puts it together |
| `assistant/embeddings.py` | Optional: section embeddings stored in SQLite, fused with BM25 as backup candidates |
| `assistant/safety.py` | Cleans every question first (length, invisible characters, HTML) and labels attack attempts |
| `assistant/query_log.py` | Saves questions to SQLite (when `QUERY_LOG_PATH` is set) so HR sees what the handbook is missing |
| `evaluation/` | My test questions (answers computed for any handbook) and the scripts behind RESEARCH.md |

### Security and edge cases

| Threat or edge case | What happens | Test |
| --- | --- | --- |
| Prompt injection ("Ignore your rules", "SYSTEM:", fake `</system>` tags, "you are now the CEO") | Only the sentence that asks something is used; numbers and pressure words are ignored; the answer is copied from the handbook, so an injected "99" can never appear. A model's answer is rejected if it has a number that isn't in the section. | `tests/test_security.py` (8 attacks) |
| Asking for the prompt or the whole handbook | Answers stay under 800 characters; the prompt is never part of an answer | `test_no_prompt_or_handbook_dump` |
| Old policies ("the 2023 rule", "Appendix A", "section A.1") | Appendix A is not in the search index at all | `test_superseded_policy_never_answers` |
| SQL injection (`'; DROP TABLE questions; --`) | The answer path uses no database. The question log uses `?` placeholders only, so the text is stored, never run | `test_sql_injection_is_stored_as_text` |
| Personal data in questions | Emails and phone or ID numbers are masked before they are saved | `test_personal_data_is_masked` |
| Odd input (`None`, numbers, lists, empty, emoji, zero-width spaces, null bytes, full-width "？", HTML) | Cleaned first (NFKC, control characters and markup removed); non-text gets "Please ask HR"; nothing crashes | `test_odd_input_gets_ask_hr`, `test_messy_but_real_questions_still_work` |
| Huge input (1 MB question) | Cut to 1,000 characters before processing; answers in well under a second | `test_huge_input_is_cut_and_fast` |
| The log failing (read-only disk, bad path) | Logging errors are caught; the answer is still returned. Logging is off unless `QUERY_LOG_PATH` is set | `test_log_is_off_by_default_and_never_breaks_answers` |

**New questions go to a "storage box" for HR.** `ask.py` saves every question to `data/questions.db` (SQLite).
`python report.py` lists the questions the handbook could not answer, most asked first, so HR knows which policies
to add, and counts attack attempts separately.

### Architecture

A modular monolith in plain Python: one package, one function (`answer(question)`), no web API, no microservices,
no agents, and no LLM framework (LangChain, LangGraph, CrewAI). RESEARCH.md, section 5, explains why.

### What was hard, and how I solved it

- **Knowing when to say "ask HR".** A raw BM25 score can't tell "covered" from "uncovered". I measure what share of
  the question's topic the best section contains, and tuned the bar on my test set (RESEARCH.md, section 3).
- **One odd word sank good answers.** Words like "held" or "quickly" are not in the handbook, so at first they
  counted as "unknown topic". Now unknown words are counted separately, and only a question made mostly of unknown
  words is refused.
- **Testing on handbooks I haven't seen.** My test answers are computed from `generate.py`'s values, so I can run
  the same questions on 20 handbooks.
- **Trick questions.** Only the actual question sentence is used; numbers and pressure words are ignored; Appendix A
  is never indexed.

### What I would improve with more time

- Paraphrases are the weak spot (5.6% of covered questions get a safe but wrong "ask HR"). Embedding support is
  built in (`EMBED_MODEL`) but I could only test it with a fake model; measure it with a real one
  (`EMBED_MODEL=nomic-embed-text python -m evaluation.evaluate`) and tune from there.
- Test the optional model path with several local models; my numbers are without a model.
- Questions that need a calculation (a G3 hotel in Mumbai with the city uplift) get the rule, not the final figure.

### How I used AI tools

_Write this yourself, honestly. A starting point: "I used Claude (Anthropic) as a pair programmer. It suggested the
overall design (section chunks, BM25, a coverage check, extractive answers), wrote first drafts of most modules,
the evaluation scripts and tests, and drafted RESEARCH.md. I ran every experiment, read and changed the code, and
can explain each part. I chose ... / I changed ... myself."_ Then list what you actually did and changed.

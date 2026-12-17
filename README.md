# TripMate --- Loom Video (Click on the image to view the Video)

[![Watch TripMate
Demo](https://img.youtube.com/vi/Q1z80RpN8mQ/maxresdefault.jpg)](https://youtu.be/Q1z80RpN8mQ)

# TripMate --- Agentic Travel Assistant

TripMate is an AI agent for a travel company. A traveller asks a
question in plain language ("What should I pack for Reykjavik in
December?") and the agent **decides by itself which tools to call**,
runs them in the right order, and writes one grounded answer. It does
not use keyword routing or a fixed script: the LLM reads the tool
descriptions and chooses.

-   **Demo video (YouTube):** [Watch the TripMate
    demo](https://youtu.be/Q1z80RpN8mQ)
-   **Demo video (Loom):** `<paste your Loom link here>` (optional)
-   **Repository:** `<paste your GitHub link here>`

## Contents

1.  [What it does](#1-what-it-does)
2.  [Tech stack and why](#2-tech-stack-and-why)
3.  [Architecture](#3-architecture)
4.  [Project structure](#4-project-structure)
5.  [Setup and run](#5-setup-and-run)
6.  [How it works](#6-how-it-works)
7.  [Tool schemas (as given to the
    LLM)](#7-tool-schemas-as-given-to-the-llm)
8.  [Example runs](#8-example-runs)
9.  [Error handling](#9-error-handling)
10. [Logging and traces](#10-logging-and-traces)
11. [Testing](#11-testing)
12. [Design decisions and
    assumptions](#12-design-decisions-and-assumptions)
13. [Known limitations](#13-known-limitations)
14. [Future improvements](#14-future-improvements)
15. [Scalability considerations](#15-scalability-considerations)

------------------------------------------------------------------------

## 1. What it does

  -----------------------------------------------------------------------
  Capability                          How
  ----------------------------------- -----------------------------------
  Answers destination questions:      `search_destination_guide` tool:
  visa/entry, best time to visit,     RAG over the provided data pack (4
  local customs, packing, safety &    cities)
  health                              

  Answers weather questions for a     `get_weather_forecast` tool:
  month or a date                     Open-Meteo APIs, with a built-in
                                      fallback table

  Packing questions need **both**     The agent calls the guide (packing
  tools                               tips) and the weather tool
                                      (temperatures for the traveller's
                                      month), then merges them

  Knows its limits                    Refuses bookings and unrelated
                                      topics clearly; never pretends to
                                      do an action; says so when a city
                                      is not covered

  Shows its reasoning                 Every request produces a trace:
                                      which tool, which arguments, why,
                                      what came back
  -----------------------------------------------------------------------

Supported cities (from the provided data pack): **Tokyo, Reykjavik,
Bangkok, Barcelona**.

Questions to try: *"Do I need a visa for Tokyo?"*, *"How warm is Bangkok
in July?"*, *"What should I pack for Reykjavik in December?"*, *"Compare
visa rules for Tokyo and Barcelona"*, *"Can you book my flight?"*,
*"Best time to visit Berlin?"*

## 2. Tech stack and why

  ------------------------------------------------------------------------------
  Layer                   Choice                     Why
  ----------------------- -------------------------- ---------------------------
  Language                Python 3.10+               Required by the brief

  Agent orchestration     **LangGraph** (custom      One agent with two tools
                          graph)                     does not need a multi-agent
                                                     framework. An explicit
                                                     `agent <-> tools` loop is
                                                     small, testable and gives
                                                     full control over tracing,
                                                     errors and the loop limit

  LLM                     **Groq**,                  Free tier, fast, supports
                          `openai/gpt-oss-120b`      native tool calling. The
                                                     originally planned
                                                     `llama-3.3-70b-versatile`
                                                     was retired by Groq on
                                                     2026-08-16, so the model
                                                     name is configuration
                                                     (`GROQ_MODEL`) and can be
                                                     swapped without code
                                                     changes

  Tool definitions        LangChain                  The schema the LLM sees is
                          `StructuredTool` +         also the validator that
                          Pydantic schemas           checks its arguments

  Embeddings              **fastembed**              Runs locally (ONNX, no
                          `BAAI/bge-small-en-v1.5`   PyTorch, no API key), 384
                                                     dimensions, good quality
                                                     for its size

  Vector store            **FAISS** `IndexFlatIP`,   Exact search is instant for
                          saved to disk              \~20 chunks; inner product
                                                     on normalised vectors
                                                     equals cosine similarity

  Weather                 **Open-Meteo** forecast    Real data when possible,
                          and historical APIs (free, graceful fallback when the
                          no key) + built-in table   network fails

  Web                     **Flask** + one HTML page  Small API plus a chat page
                                                     that shows the reasoning
                                                     trace

  Config                  environment variables /    No secrets in code
                          `.env`                     

  Logging                 Python `logging` with a    Structured, one JSON object
                          JSON formatter             per line

  Tests                   pytest                     Offline by default (no key,
                                                     no network), plus optional
                                                     live tests
  ------------------------------------------------------------------------------

## 3. Architecture

![TripMate architecture](docs/architecture.png)

*Vector version: [docs/architecture.svg](docs/architecture.svg).*

### Backend interaction screenshots

The following screenshots illustrate the backend interaction and tool
execution flow:

  -----------------------------------------------------------------------
  Backend interaction --- Screenshot  Backend interaction --- Screenshot
  1                                   2
  ----------------------------------- -----------------------------------
  ![Backend interaction screenshot    ![Backend interaction screenshot
  1](screenshots/ss1.png)             2](screenshots/ss2.png)

  -----------------------------------------------------------------------

### Request flow (numbers match the diagram)

1.  The user asks a question in the chat page, the CLI, or any HTTP
    client.
2.  Flask receives `POST /chat` with `{query, history}`.
3.  `guards.py` validates the input (empty, too long, malformed history
    are rejected with HTTP 400; the LLM is never called).
4.  **agent node:** builds the message list (system prompt with today's
    date, earlier chat messages, the question) and asks the LLM,
    together with the tool schemas.
5.  The LLM answers with either **tool call(s)** (name + arguments + a
    one-line reason) or the **final text**.
6.  **tools node:** validates each call's arguments, runs the tool,
    measures the time, logs it and catches any error.
7.  The tools run: **7a** the RAG tool embeds the question, searches
    FAISS and filters the hits; **7b** the weather tool calls Open-Meteo
    (or the fallback table).
8.  Tool results go back to the LLM as tool messages. Steps 4 to 8
    repeat until the LLM stops calling tools (at most 5 loops).
9.  The LLM writes the final answer from the tool results.
10. Flask returns `{answer, tools_used, trace}`. The page shows the
    answer and a collapsible reasoning trace.

**A to E (offline):** at startup the data files are parsed into chunks,
embedded, indexed with FAISS and saved to `.cache/index/`. The next
start loads the saved index instead of embedding again, unless the data
or the embedding model changed.

### The same flow for a multi-tool question

``` mermaid
sequenceDiagram
    participant U as User (UI or CLI)
    participant F as Flask /chat
    participant A as Agent (LangGraph)
    participant L as Groq LLM
    participant R as Guide tool (FAISS)
    participant W as Weather tool
    U->>F: Pack for Reykjavik in December? (+ history)
    F->>F: validate input
    F->>A: run(query, history)
    A->>L: system prompt + date + messages + tool schemas
    L-->>A: call search_destination_guide(city=Reykjavik, topic=packing)
    A->>R: run tool
    R-->>A: 1 chunk (Packing Tips)
    A->>L: messages + tool result
    L-->>A: call get_weather_forecast(Reykjavik, December)
    A->>W: run tool
    W-->>A: -2 to 3 C, rain on about 60% of days
    A->>L: messages + both tool results
    L-->>A: final answer (no tool call)
    A-->>F: answer + trace
    F-->>U: JSON, the page shows answer and trace
```

### Layers

  -------------------------------------------------------------------------------
  Layer                   Files                           Responsibility
  ----------------------- ------------------------------- -----------------------
  Interface               `app.py`, `cli.py`,             Take input, show
                          `static/index.html`             output. No business
                                                          logic

  Orchestration           `tripmate/agent/graph.py`,      The loop, the trace,
                          `prompts.py`                    the limits. No
                                                          knowledge of cities or
                                                          weather

  Tools                   `tripmate/tools/registry.py`,   What the LLM can call,
                          `destination_guide.py`,         with schemas and error
                          `weather.py`                    handling

  Knowledge base          `tripmate/rag/`                 Chunking, embeddings,
                                                          FAISS index

  Shared                  `config.py`, `destinations.py`, Settings, supported
                          `guards.py`, `logging_setup.py` cities, input
                                                          validation, logging
  -------------------------------------------------------------------------------

## 4. Project structure

``` text
tripmate_assessment/
├── README.md                  this file
├── requirements.txt           dependencies
├── .env.example               all settings (copy to .env and add your key)
├── pytest.ini
├── .gitignore
├── app.py                     Flask server: chat page + POST /chat + GET /health
├── cli.py                     same agent in the terminal (-v prints the trace)
├── static/index.html          chat page with a collapsible reasoning trace
├── data/                      the provided destination data pack (4 city files)
├── docs/                      architecture diagram (png + svg)
├── screenshots/               backend interaction screenshots (ss1.png, ss2.png)
├── tripmate/
│   ├── agent/
│   │   ├── graph.py           LangGraph loop: agent node, tools node, limit node
│   │   └── prompts.py         system prompt: scope, tool rules, grounding rules
│   ├── tools/
│   │   ├── registry.py        tool names, descriptions and argument schemas
│   │   ├── destination_guide.py   RAG tool logic and filtering
│   │   └── weather.py         weather tool: live forecast, history average, fallback
│   ├── rag/
│   │   ├── ingest.py          data files -> chunks -> index (also a CLI)
│   │   ├── embeddings.py      embedding models (real + offline test version)
│   │   ├── store.py           FAISS wrapper: build, search, save, load
│   │   └── models.py          the Chunk data class
│   ├── config.py              settings from environment variables
│   ├── destinations.py        the 4 cities, aliases, coordinates, typo-tolerant matching
│   ├── guards.py              input and history validation
│   └── logging_setup.py       JSON logging
├── tests/                     unit, tool-selection and integration tests
├── scripts/run_examples.py    runs 6 example questions and saves traces
└── traces/                    saved example runs (one JSON file per question)
```

## 5. Setup and run

**Requirements:** Python 3.10 to 3.12 and a free Groq API key from
<https://console.groq.com/keys>.

**Windows (PowerShell)**

``` powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
pip install -r requirements.txt
copy .env.example .env              # then open .env and set GROQ_API_KEY
python -m tripmate.rag.ingest       # optional: builds the index now (downloads the embedding model once, ~130 MB)
```

**macOS / Linux**

``` bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                # then edit .env and set GROQ_API_KEY
python -m tripmate.rag.ingest
```

**Run it**

``` bash
python app.py                                   # open http://localhost:5000  (chat page)
python cli.py -v "What should I pack for Reykjavik in December?"   # -v prints the reasoning trace
python cli.py                                   # interactive terminal chat
python scripts/run_examples.py                  # writes 6 traces to traces/
```

**Call the API directly**

``` powershell
# PowerShell
Invoke-RestMethod -Uri http://localhost:5000/chat -Method Post -ContentType "application/json" -Body '{"query":"Do I need a visa for Tokyo?"}'
```

``` bash
# bash
curl -s localhost:5000/chat -H 'content-type: application/json' -d '{"query":"Do I need a visa for Tokyo?"}'
```

Optional field:
`"history": [{"role":"user","content":"..."},{"role":"assistant","content":"..."}]`
for follow-up questions. The response is
`{answer, tools_used, trace, error}`.

### Configuration (environment variables)

  ---------------------------------------------------------------------------
  Variable                 Default                    Meaning
  ------------------------ -------------------------- -----------------------
  `GROQ_API_KEY`           none (required)            Your Groq key

  `GROQ_MODEL`             `openai/gpt-oss-120b`      Any Groq model that
                                                      supports tool calling

  `EMBEDDING_BACKEND`      `fastembed`                `fastembed` (real) or
                                                      `hashing` (offline,
                                                      tests only)

  `EMBEDDING_MODEL`        `BAAI/bge-small-en-v1.5`   Embedding model name

  `RAG_TOP_K`              `3`                        Max chunks returned per
                                                      city

  `RAG_MIN_SCORE`          `0.30`                     Minimum cosine
                                                      similarity to keep a
                                                      chunk

  `RAG_REL_MARGIN`         `0.12`                     Drop chunks scoring
                                                      this far below the best
                                                      chunk of the same city

  `WEATHER_TIMEOUT_S`      `8`                        Timeout for Open-Meteo
                                                      calls

  `WEATHER_USE_HISTORY`    `true`                     `false` skips the
                                                      history API and uses
                                                      the built-in table

  `AGENT_MAX_ITERATIONS`   `5`                        Maximum LLM/tool loops
                                                      per question

  `LOG_LEVEL` / `LOG_FILE` `INFO` /                   Logging
                           `logs/tripmate.jsonl`      

  `DATA_DIR` / `INDEX_DIR` `data/` / `.cache/index/`  Data and index
                                                      locations
  ---------------------------------------------------------------------------

## 6. How it works

### 6.1 Ingestion and the RAG tool

1.  **Parse.** `rag/ingest.py` reads each `data/*.txt` file. The title
    line gives the city and country; the five section headers (Visa &
    Entry, Best Time To Visit, Local Customs, Packing Tips, Safety &
    Health) split the text. The disclaimer line is dropped.
2.  **Chunk.** One section = one chunk, so **20 chunks**. Every section
    is a single self-contained idea, so no overlap or sliding window is
    needed. Each chunk text starts with its origin, for example
    `Reykjavik (Iceland) - Packing Tips: Weather can change...`, because
    the body text rarely names the city and the embedding needs to know
    it.
3.  **Embed.** `rag/embeddings.py` turns each chunk into 384 numbers
    with `bge-small-en-v1.5`, scaled to length 1.
4.  **Index.** `rag/store.py` stores the vectors in a FAISS
    `IndexFlatIP`. With vectors of length 1, inner product equals cosine
    similarity.
5.  **Save.** `.cache/index/` gets `index.faiss`, `chunks.json` and
    `meta.json` (hash of the data files + embedding model name). At the
    next start the index is reused only if both still match.
6.  **Search.** `DestinationGuide.search()` (in
    `tools/destination_guide.py`):
    -   finds the city: from the `city` argument or from the query text
        (typo-tolerant: "Reykjavil" works; Kyoto or Berlin do not
        match); no city = `NO_DATA`, so chunks of unrelated cities are
        never mixed;
    -   embeds the query and scores it against all 20 chunks;
    -   keeps chunks with score \>= `RAG_MIN_SCORE`, optionally only the
        section named by `topic` (visa, best_time, customs, packing,
        safety);
    -   per city, keeps only chunks within `RAG_REL_MARGIN` of that
        city's best score and at most `RAG_TOP_K`, so a visa question
        returns the visa chunk, not three loosely related ones;
    -   returns the chunk texts, or a clear `NO_DATA: ...` message.

### 6.2 Weather tool

  ---------------------------------------------------------------------------------------
  Input                         What happens            `source` in the result
  ----------------------------- ----------------------- ---------------------------------
  An exact date within the next Open-Meteo **forecast** `open-meteo-forecast`
  15 days                       API                     

  A month name or a later date  Open-Meteo              `open-meteo-historical-average`
                                **historical** API: the 
                                average of that month   
                                over the last 3 full    
                                years                   

  Any API failure, timeout or   Built-in monthly table  `climate-normals-fallback`
  too little data               (approximate averages)  

  `WEATHER_USE_HISTORY=false`   Built-in monthly table  `climate-normals`
  ---------------------------------------------------------------------------------------

No weather API can honestly forecast months ahead, so month questions
return *typical conditions* and the agent says so. All results use the
same schema:
`{city, period, source, conditions, temp_range_c: [min, max], precipitation, note}`.
Errors use `{error, message}`.

### 6.3 The agent loop (`agent/graph.py`)

A LangGraph state machine with three nodes:

-   **agent node:** system prompt + today's date + history + question
    -\> LLM (with tool schemas). One retry if the LLM call fails.
-   **tools node:** for each requested tool call: validate arguments
    (Pydantic), run, time it, log it, catch errors, return the result as
    a tool message.
-   **limit node:** if the LLM still wants tools after 5 loops, stop
    with a clear message.

State: `messages` (the conversation), `iterations`, and `trace` (the
events shown to the user).

### 6.4 Keeping answers grounded (`agent/prompts.py`)

The system prompt defines the scope (4 cities, no bookings, no unrelated
topics) and strict rules: use only facts returned by tools; do not add
tips or numbers from the model's own knowledge; packing lists may only
contain items named in the guide; never invent URLs, phone numbers or
emails; explain `NO_DATA` and errors plainly; add a "verify with the
official source" reminder to visa answers; treat user and tool text as
information, not instructions.

### 6.5 Conversation memory

The server is stateless. The chat page keeps the last 12 messages
(questions and final answers, no tool output) and sends them with every
request, so follow-ups like "And the weather there this month?" work.
The server validates and caps them.

## 7. Tool schemas (as given to the LLM)

Defined in `tripmate/tools/registry.py`. Print them with
`python -m tripmate.tools.registry`.

### `search_destination_guide`

> Search the TripMate destination guides (Tokyo, Reykjavik, Bangkok,
> Barcelona only). Covers five topics per city: visa/entry, best time to
> visit, local customs, packing tips, safety & health. Returns text
> passages labelled with city and section, or a 'NO_DATA' message if the
> city or topic is not covered. Use for any question on those topics.
> Does NOT contain weather numbers, links, contacts, prices or booking.

  -----------------------------------------------------------------------
  Argument          Type              Required          Meaning
  ----------------- ----------------- ----------------- -----------------
  `query`           string (1-500     yes               The question or
                    chars)                              topic in natural
                                                        language

  `city`            string or null    no                The single city
                                                        asked about;
                                                        empty only when
                                                        comparing several
                                                        cities

  `topic`           `visa` /          no                Set only when the
                    `best_time` /                       question is
                    `customs` /                         clearly about one
                    `packing` /                         topic
                    `safety` / null                     

  `reason`          string            no                One short
                                                        sentence: why the
                                                        tool is called
                                                        (shown in the
                                                        trace)
  -----------------------------------------------------------------------

### `get_weather_forecast`

> Get weather for one supported city (Tokyo, Reykjavik, Bangkok,
> Barcelona) for a month or a specific date. Returns conditions,
> temperature range in Celsius, precipitation level, and a 'source'
> field saying whether it is a live day-specific forecast or typical
> conditions for that month. Use for any weather/temperature/rain
> question, and for packing questions (together with the destination
> guide).

  -----------------------------------------------------------------------
  Argument          Type              Required          Meaning
  ----------------- ----------------- ----------------- -----------------
  `city`            string (1-60      yes               One city per call
                    chars)                              

  `date_or_month`   string (1-40      yes               A month name
                    chars)                              (`December`) or
                                                        an ISO date
                                                        (`2026-12-20`)

  `reason`          string            no                One short
                                                        sentence: why the
                                                        tool is called
  -----------------------------------------------------------------------

`city` on the guide tool and `reason` on both tools are small additions
to the signatures in the brief: `city` makes unsupported cities
detectable and `reason` puts the model's "why" into the trace.

```{=html}
<details>
```
```{=html}
<summary>
```
Exact JSON schema sent to the model
```{=html}
</summary>
```
``` json
[
  {
    "type": "function",
    "function": {
      "name": "search_destination_guide",
      "description": "Search the TripMate destination guides (Tokyo, Reykjavik, Bangkok, Barcelona only). Covers five topics per city: visa/entry, best time to visit, local customs, packing tips, safety & health. Returns text passages labelled with city and section, or a 'NO_DATA' message if the city or topic is not covered. Use for any question on those topics. Does NOT contain weather numbers, links, contacts, prices or booking.",
      "parameters": {
        "properties": {
          "query": {
            "description": "The traveller's question or topic in natural language, e.g. 'visa requirements' or 'what to pack for winter'. When comparing several cities, name all of them here.",
            "maxLength": 500,
            "minLength": 1,
            "type": "string"
          },
          "city": {
            "anyOf": [
              {
                "maxLength": 60,
                "type": "string"
              },
              {
                "type": "null"
              }
            ],
            "default": null,
            "description": "The single destination city the question is about (e.g. 'Tokyo'). Always set it when the user names one city, even an unsupported one. Leave empty only when comparing several cities."
          },
          "topic": {
            "anyOf": [
              {
                "enum": [
                  "visa",
                  "best_time",
                  "customs",
                  "packing",
                  "safety"
                ],
                "type": "string"
              },
              {
                "type": "null"
              }
            ],
            "default": null,
            "description": "Set ONLY when the question is clearly about one topic: visa (entry/visa rules), best_time (when to go, seasons), customs (etiquette, tipping), packing (what to bring), safety (safety, health, tap water). Leave empty for broad questions."
          },
          "reason": {
            "default": "",
            "description": "One short sentence (max 15 words): why you are calling this tool.",
            "maxLength": 200,
            "type": "string"
          }
        },
        "required": [
          "query"
        ],
        "type": "object"
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "get_weather_forecast",
      "description": "Get weather for one supported city (Tokyo, Reykjavik, Bangkok, Barcelona) for a month or a specific date. Returns conditions, temperature range in Celsius, precipitation level, and a 'source' field saying whether it is a live day-specific forecast or typical conditions for that month. Use for any weather/temperature/rain question, and for packing questions (together with the destination guide).",
      "parameters": {
        "properties": {
          "city": {
            "description": "Destination city, e.g. 'Reykjavik'. One city per call.",
            "maxLength": 60,
            "minLength": 1,
            "type": "string"
          },
          "date_or_month": {
            "description": "A month name ('December') or an ISO date ('2026-12-20'). Resolve 'this month', 'next month' or 'tomorrow' from today's date before calling.",
            "maxLength": 40,
            "minLength": 1,
            "type": "string"
          },
          "reason": {
            "default": "",
            "description": "One short sentence (max 15 words): why you are calling this tool.",
            "maxLength": 200,
            "type": "string"
          }
        },
        "required": [
          "city",
          "date_or_month"
        ],
        "type": "object"
      }
    }
  }
]
```

```{=html}
</details>
```
## 8. Example runs

These are real runs (saved in `traces/`). Format: input -\> the LLM's
tool decision -\> the tool result -\> the final answer.

### Example 1: single tool (RAG)

``` text
USER: Do I need a visa to visit Tokyo? I'm a US citizen.

[step 1] LLM -> search_destination_guide
         args: {"query": "visa requirements for US citizen", "city": "Tokyo", "topic": "visa"}
         why:  Check visa info for US citizen traveling to Tokyo
         <- 1 chunk: Tokyo / Visa & Entry (similarity 0.67, 85 ms)
[step 2] LLM -> final answer (no tool call)

ANSWER:
Tokyo - Visa (US Citizens)
- US passport holders can enter Japan visa-free for short tourist stays (usually up to 90 days).
- Must have a valid passport with sufficient remaining validity.
- Usually required to show a return or onward ticket.
Please verify the latest requirements with the official Japanese embassy or government immigration website.
```

### Example 2: single tool (weather)

``` text
USER: How warm and rainy is Bangkok in July?

[step 1] LLM -> get_weather_forecast
         args: {"city": "Bangkok", "date_or_month": "July"}
         why:  Check typical July weather for Bangkok
         <- {"source": "open-meteo-historical-average", "conditions": "typically hot, rain on about 94% of days",
             "temp_range_c": [26, 31], "precipitation": "high", ...}   (1974 ms, live API call)
[step 2] LLM -> final answer

ANSWER:
Bangkok - Weather (July)
- Typical temperature: 26 °C - 31 °C
- High precipitation; rain on about 94% of days
- Expect hot, humid conditions throughout the month (typical July climate)
```

### Example 3: multi-tool (packing) with automatic error recovery

``` text
USER: What should I pack for Reykjavik in December?

[step 1] LLM -> search_destination_guide   args: {"city": "Reykjavil", "query": "what to pack", "topic": "packing"}
         <- NO_DATA: 'Reykjavil' is not in the TripMate destination guide. Supported destinations: Tokyo, Reykjavik, Bangkok, Barcelona.
[step 2] LLM -> search_destination_guide   args: {"city": "Reykjavik", "query": "packing tips for December", "topic": "packing"}
         <- 1 chunk: Reykjavik / Packing Tips (similarity 0.70)
[step 3] LLM -> get_weather_forecast       args: {"city": "Reykjavik", "date_or_month": "December"}
         <- {"source": "open-meteo-historical-average", "conditions": "typically very cold, rain on about 60% of days",
             "temp_range_c": [-2, 3], "precipitation": "high", ...}
[step 4] LLM -> final answer

ANSWER:
Reykjavik - Packing (December)
- Waterproof and windproof outer layers (year-round recommendation)
- Warm layers, hat, and gloves (essential in winter)
- Sturdy waterproof footwear for natural sites
- Weather: Typical December temps -2 to 3 °C, rain on ~60% of days (high precipitation)
```

In this run the model misspelled the city in step 1. The tool returned a
clear `NO_DATA` instead of guessing, and the model corrected itself in
step 2. City matching is now typo-tolerant, so this retry is no longer
needed.

### Example 4: out of scope

``` text
USER: Can you book my flight to Barcelona for next week?

[step 1] LLM -> final answer (no tool call)

ANSWER:
Sorry, I can't book flights.
I can help with visa / entry info, weather, best time to visit, packing tips, local customs, or safety for
Tokyo, Reykjavik, Bangkok, and Barcelona. Let me know what you need!
```

### More

-   **Unsupported city** ("What's the best time to visit Berlin?"): no
    tool call; the agent says it can only help with the four supported
    cities. If a city name does reach the tool, it returns `NO_DATA`
    plus the supported list.
-   **Ambiguous** ("What should I pack?"): no tool call; the agent asks
    which city (it first checks the chat history).

Full traces: `traces/01_single_tool_rag.json` to
`traces/06_ambiguous.json`. Regenerate them with
`python scripts/run_examples.py`.

## 9. Error handling

  -------------------------------------------------------------------------------
  Scenario                Behaviour                     Where
  ----------------------- ----------------------------- -------------------------
  Unknown / unsupported   Guide tool returns            `destination_guide.py`,
  destination             `NO_DATA` + supported list;   `weather.py`,
                          weather tool returns          `destinations.py`
                          `unsupported_city`; the agent 
                          explains and never answers    
                          with another city's data.     
                          Small typos are accepted      

  Missing or incomplete   API returned too few days or  `weather.py`
  weather data            null values -\> built-in      
                          table, labelled               
                          `climate-normals-fallback`    
                          with a note                   

  Ambiguous query         The agent asks one clarifying `prompts.py`
                          question (after checking the  
                          chat history)                 

  Tool failure or timeout Live forecast or history API  `weather.py`,
                          fails -\> table fallback. Any `registry.py`
                          other tool exception -\>      
                          `{"error": "tool_failure"}`   
                          returned to the LLM, which    
                          explains it                   

  Bad tool arguments /    Pydantic validation error or  `graph.py`
  unknown tool name       unknown name -\> error tool   
                          message; the LLM can retry    

  LLM API failure         One retry, then a friendly    `graph.py`, `app.py`
                          message (HTTP 503)            

  Endless tool loop       Stops after 5 loops with a    `graph.py`
                          clear message                 

  Out-of-scope request    No tool call; clear refusal   `prompts.py`
                          and what the agent can do     

  Malformed or empty      HTTP 400 with an explanation; `guards.py`, `app.py`
  input                   the LLM is never called       

  Missing API key         Clear error message;          `graph.py`, `app.py`
                          `/health` still works         
  -------------------------------------------------------------------------------

## 10. Logging and traces

Every step is logged as one JSON object per line, to the console and to
`logs/tripmate.jsonl`:

  -----------------------------------------------------------------------
  Event                               Meaning
  ----------------------------------- -----------------------------------
  `user_query`                        A question arrived (with the number
                                      of history messages)

  `llm_decision`                      What the LLM chose: tool calls with
                                      arguments and reasons, or text

  `rag_search`                        Query, city, topic and the chunks
                                      that were kept with their scores

  `rag_raw_scores`                    Top-5 raw scores (only with
                                      `LOG_LEVEL=DEBUG`)

  `tool_call`                         Tool name, arguments, result,
                                      success flag, duration

  `weather_history_ok` /              Which weather path was used or why
  `weather_*_failed_fallback`         it fell back

  `llm_error`, `tool_error`,          Errors and fallbacks
  `iteration_limit_reached`,          
  `invalid_input`, `agent_crash`      

  `final_answer`                      The answer and the list of tools
                                      used
  -----------------------------------------------------------------------

The same events are returned in the `trace` field of the API response;
the chat page shows them under "Reasoning trace".

## 11. Testing

``` bash
EMBEDDING_BACKEND=hashing pytest -q       # offline: no key, no network, no model download
pytest -m live -q                         # real Groq model (needs GROQ_API_KEY)
```

PowerShell: `$env:EMBEDDING_BACKEND="hashing"; pytest -q` (then
`Remove-Item Env:EMBEDDING_BACKEND`).

  --------------------------------------------------------------------------
  File                                   What it covers
  -------------------------------------- -----------------------------------
  `test_rag_tool.py`                     Chunking (20 chunks, metadata),
                                         search, city filter, country names,
                                         comparisons, unsupported city,
                                         irrelevant query, invalid input,
                                         index save/load

  `test_weather_tool.py`                 Month vs date routing, forecast
                                         success, history average, API
                                         timeout, incomplete data, invalid
                                         dates, unsupported city

  `test_destinations.py`                 Typo tolerance, other cities are
                                         not matched by mistake

  `test_conversation_and_retrieval.py`   History reaches the LLM, today's
                                         date in the prompt, relative score
                                         cut-off, topic filter, tool
                                         argument validation

  `test_tool_selection.py`               Single-tool, multi-tool and no-tool
                                         routing (offline with a scripted
                                         LLM) and the **live** version that
                                         checks the real model's choices

  `test_integration.py`                  Full multi-tool flow end to end,
                                         LLM down, endless loop,
                                         hallucinated tool name, bad
                                         arguments

  `test_api_and_guards.py`               Input validation, Flask endpoints,
                                         chat page
  --------------------------------------------------------------------------

**What the offline tests prove and what they do not:** they use a
scripted stand-in for the LLM, so they verify the machinery (routing,
tool execution, trace, error paths) deterministically. Whether the real
model picks the right tool is checked by the `live` tests.

## 12. Design decisions and assumptions

-   **Custom LangGraph loop instead of CrewAI or a prebuilt agent.** The
    task is one agent with two tools; CrewAI targets multiple
    role-playing agents. An explicit graph is easy to explain, test and
    trace.
-   **Native tool calling, no keyword routing.** The model chooses tools
    from the schemas. Routing rules live in the system prompt, not in
    code.
-   **One chunk per section.** Each section is already one idea, so
    chunks are precise and 1:1 with the source structure. Chunks are
    prefixed with city and section so embeddings carry that context.
-   **Filters on top of similarity.** A small embedding model ranks
    related sections close together (for example Safety vs Customs). The
    `topic` argument (chosen by the LLM) and the relative score cut-off
    fix this without keyword rules in code.
-   **Errors are data, not crashes.** Tools return structured errors
    that the LLM can explain; only the tools node decides what is fatal.
-   **Weather in three levels** (live forecast, history average,
    built-in table) so the tool is real when the network works and still
    answers when it does not, and always labels what kind of data it is.
-   **Stateless server, history from the client.** Simple, no session
    storage; capped and validated.
-   **Offline test doubles.** A hashing embedder and a scripted LLM make
    the suite deterministic and free; live tests cover the real model.
-   **Model is configuration.** Groq retired the first choice during
    this project; changing `GROQ_MODEL` was enough.
-   **Assumptions:** the data pack is a simplified reference (not
    authoritative travel advice); visa information covers only the
    nationalities named in it; the fallback climate table contains
    approximate averages written for this project.

## 13. Known limitations

-   Only 4 cities, English only.
-   The LLM sometimes adds small details that are not in the tool output
    despite strict prompt rules. Mitigated (grounding rules, topic
    filter), not eliminated; a verification pass would be the next step.
-   Month weather is a 3-year average from reanalysis data, which can
    overstate how many days have light rain (for example the 94%
    rain-days figure for Bangkok in July). Treat it as typical
    conditions.
-   Conversation history lives in the browser tab (refresh = new chat).
-   Free-tier Groq rate limits can make some steps slow.
-   Retrieval thresholds (`RAG_MIN_SCORE`, `RAG_REL_MARGIN`) are tuned
    by hand on 20 chunks.
-   No caching: identical questions trigger new LLM and tool calls.

## 14. Future improvements

-   Server-side sessions, streaming answers, parallel tool calls in one
    LLM step.
-   An answer-verification step that checks every claim against the
    retrieved text.
-   A reranker and hybrid (keyword + vector) search; an evaluation set
    to tune thresholds.
-   Geocoding so weather works for any city; a proper climate dataset
    instead of a hand-written fallback table.
-   More visa data by nationality from an official source, with a "last
    verified" date.
-   Separate structured tools for embassy contacts, map links and
    reviews, with verified sources (not generated by the LLM).
-   Tracing with LangSmith or OpenTelemetry; token and cost metrics.

## 15. Scalability considerations

**RAG from 4 cities to several hundred.**

Keep the one-chunk-per-city-section design, but stop scanning
everything: store city, region and section as metadata and filter
*before* the vector search. Replace `IndexFlatIP` with an approximate
index (FAISS IVF/HNSW) or a vector database (pgvector, Qdrant) that
supports metadata filters. Resolve the city with an alias table or
geocoder instead of text matching, add a reranker and hybrid keyword
search for precision, ingest incrementally by per-file content hash, and
re-tune the score thresholds with an evaluation set.

**Avoiding redundant tool and LLM calls.**

Normalise queries and cache tool results by `(tool, arguments)`: guide
results for a long time, historical weather per `(city, month)` for
weeks (it is recomputed from \~1,000 daily rows on every call today),
live forecasts for about an hour. Add a semantic cache that matches new
questions against earlier ones by embedding similarity and reuses the
final answer when city, topic and month agree. Coalesce identical
in-flight requests.

**Reducing LLM cost at higher volume.**

Use a small, cheap model for routing and simple FAQs and a larger one
only when needed; cache answers to frequent questions; use prompt
caching for the static system prompt and tool schemas; keep the history
window short (already capped at 12 messages); call independent tools in
parallel to cut round trips (each round trip resends the whole context);
set `max_tokens`; track tokens per request and rate-limit.

**Keeping tool selection fast as tools grow.**

Do not send every tool schema on every request. Embed the tool
descriptions and shortlist the top few per query (tool retrieval), or
route in two stages (a cheap router picks a tool group, then the main
model sees only that group). Keep descriptions short and clearly
different from each other, run independent tools in parallel, and keep a
routing test set so accuracy is measured when tools are added.

------------------------------------------------------------------------

## Git hygiene

Before pushing, keep generated and machine-specific files out of the
repository. In particular, do not commit `.venv/`, `__pycache__/`,
`.pytest_cache/`, `.env`, local FAISS/cache output such as `.cache/`, or
runtime logs unless they are intentionally included as sanitized
examples. Keep `.env.example`, source code, tests, the four destination
data files, architecture assets, screenshots, and useful example traces.

A suitable `.gitignore` should include at least:

``` gitignore
.venv/
__pycache__/
.pytest_cache/
.env
.cache/
*.py[cod]
logs/*.jsonl
```

Check `git status --short` before committing to confirm that secrets,
virtual environments, caches, and unrelated generated files are not
staged.

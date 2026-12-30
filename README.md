<div align="center">

# smart-rag

**Ask questions about your own documents and get answers you can check.**

Upload reports, spreadsheets, e-mails or recordings. smart-rag finds the right passages,
writes an answer, draws charts, and links every claim to its source.

[Quick start](#quick-start) · [Features](#features) · [How it works](#how-it-works) · [Settings](#settings) · [Running it for real](docs/PRODUCTION.md)

<img src="docs/images/chat.jpg" alt="An answer in smart-rag with a chart, a table and links to its sources" width="100%"/>

<sub>The pictures on this page use sample data.</sub>

</div>

## Features

- **Answers with sources.** Every claim links to the passage it came from. If the documents don't contain the answer, it is told to say so.
- **Many file types.** PDF, Word, PowerPoint, Excel, CSV, web pages, e-books, e-mail, images and text, up to 50 MB each. Audio and video work after installing an extra package.
- **Charts and exact numbers.** The assistant calculates with a real calculator tool and can draw 12 kinds of charts.
- **Two ways to search.** Search by meaning and by exact words together, plus a knowledge graph of people, companies and products.
- **Workspaces.** Separate documents and chats for each project, with viewer, editor and owner roles.
- **Saved prompts and skills.** Reuse good questions, or teach the assistant how you like a task done.
- **Connected tools.** Add outside tools (MCP servers) and choose which ones need your approval.
- **Deep Research.** Turns one question into a plan and a longer report with sources. Needs a Claude API key.
- **Costs in view.** Tokens and estimated cost for each answer, and monthly spending limits.
- **Your choice of AI.** Google Gemini (default), Anthropic Claude, or local models with Ollama.

Built in for real use: login, private documents, an activity log, daily backups with restore, charts and alerts, and automatic https on a server.

<table>
<tr>
<td width="50%"><img src="docs/images/new-chat.jpg" alt="New chat page with suggested questions"/><br/><sub>A new chat suggests questions your documents can answer.</sub></td>
<td width="50%"><img src="docs/images/documents.jpg" alt="Documents page with the status of each file"/><br/><sub>Each file shows if it is ready, or why it failed.</sub></td>
</tr>
</table>

## Quick start

You need [Docker](https://www.docker.com/products/docker-desktop/), [Git](https://git-scm.com/downloads), and a [Gemini API key](https://aistudio.google.com/apikey). Allow about 8 GB of memory and 20 GB of disk space.

**1. Get the code and create the settings file**

```bash
git clone https://github.com/PritheevLingeswaran/rag.git
cd rag
sh ops/init-env.sh
```

The last command creates a file called `.env` with strong passwords. On Windows, run these commands in **Git Bash**, which comes with Git.

**2. Add your API key**

Open `.env` and set:

```bash
GOOGLE_AI_API_KEY=your-key
```

**3. Start it**

```bash
docker compose up -d
```

The first start takes a while: it builds the app and downloads about 3 GB of AI models.

**4. Open http://localhost:5174 and create your account**

The first account becomes the administrator, and sign-up closes after that. Then add your files, wait until they are **Ready**, and ask a question.

| Address | What it is |
|---|---|
| http://localhost:5174 | The app |
| http://localhost:3001 | Charts and alerts (user `admin`, password `GRAFANA_ADMIN_PASSWORD` in `.env`) |
| http://localhost:8080/docs | API reference |

All of them can only be opened from your own computer.

### Everyday commands

| I want to | Command |
|---|---|
| Stop the app (nothing is lost) | `docker compose stop` |
| Start it again | `docker compose up -d` |
| Update after changing the code | `docker compose up -d --build` |
| See what went wrong | `docker compose logs --tail 100 backend` |
| Make a backup now | `docker compose exec backup sh /backup.sh now` |
| Reset a password | `docker compose exec backend python -m app.set_password you@example.com` |

Restoring a backup, alert e-mails and moving to a server are explained in **[docs/PRODUCTION.md](docs/PRODUCTION.md)**.

## How it works

```mermaid
flowchart LR
    You([You]) --> Web[Website<br/>React + nginx]
    Web --> API[Backend<br/>FastAPI]
    API -- new documents --> Worker[Worker<br/>reads documents]
    API --> DB[(PostgreSQL<br/>accounts, chats,<br/>word search)]
    API --> Vec[(ChromaDB<br/>search by meaning)]
    API --> KG[(LightRAG<br/>knowledge graph)]
    API --> LLM[Gemini, Claude<br/>or Ollama]
    Worker --> DB & Vec & KG & LLM
```

**When you add a file**

1. The file is read, including its headings, tables and pictures.
2. The text is split into passages, and pictures and tables get a short description.
3. The passages are stored for searching by meaning and by exact words.
4. People, companies, products and how they relate go into the knowledge graph.

**When you ask a question**

1. The assistant chooses its tools: search, read a document, look for exact text, or calculate.
2. Search finds about 20 candidate passages, and a second model sorts them by how well they fit.
3. The AI writes the answer from the best passages and links each claim to its source.

Finding and sorting passages runs on your own machine. With Gemini or Claude, the passages needed for reading, describing and answering are sent to that company. With Ollama as the chat model and `sentence_transformers` for the knowledge graph, everything stays on your machine.

## Settings

Settings are in `.env`. After a change, run `docker compose up -d`. These are the most useful ones; [`.env.example`](.env.example) explains many more.

| Setting | Default | What it does |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini`, `anthropic` or `ollama` |
| `GOOGLE_AI_API_KEY` | | Key for Gemini |
| `LLM_MODEL_FAST` | `gemini-3.5-flash-lite` | Gemini model |
| `ANTHROPIC_API_KEY` | | Key for Claude; also turns on Deep Research |
| `OLLAMA_MODEL` | `gemma3:12b` | Local model |
| `KG_EMBEDDING_PROVIDER` | `gemini` | `sentence_transformers` keeps the knowledge graph local |
| `NEXUSRAG_KG_LANGUAGE` | `English` | Language of the knowledge graph |
| `NEXUSRAG_ENABLE_KG` | `true` | `false` makes adding files faster, without the graph |
| `NEXUSRAG_RERANKER_MODEL` | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Model that sorts passages; this one is light enough for a laptop |
| `NEXUSRAG_AUTH_MODE` | `required` | `none` turns login off, only for your own computer |
| `NEXUSRAG_DEFAULT_USER_MONTHLY_BUDGET_USD` | `0` | Monthly limit per person; `0` means no limit |
| `BACKUP_DIR` | `./backups` | Where the daily backups go |

The names start with `NEXUSRAG_` because smart-rag is built on [NexusRAG](#credits-and-license).

<details>
<summary><b>Use Claude instead of Gemini</b></summary>

```bash
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your-key
ANTHROPIC_MODEL=claude-sonnet-5-5

# Claude cannot create the knowledge graph's search data, so do that locally
KG_EMBEDDING_PROVIDER=sentence_transformers
KG_EMBEDDING_MODEL=BAAI/bge-m3
KG_EMBEDDING_DIMENSION=1024
```

</details>

<details>
<summary><b>Use local models with Ollama</b></summary>

Install [Ollama](https://ollama.com), run `ollama pull gemma3:12b`, then set:

```bash
LLM_PROVIDER=ollama
OLLAMA_HOST=http://host.docker.internal:11434
OLLAMA_MODEL=gemma3:12b

KG_EMBEDDING_PROVIDER=sentence_transformers
KG_EMBEDDING_MODEL=BAAI/bge-m3
KG_EMBEDDING_DIMENSION=1024
```

Local models need a strong computer.

</details>

<details>
<summary><b>Connect Cursor, Claude Desktop or another MCP client</b></summary>

smart-rag has its own MCP server at `http://localhost:8001/mcp`. It lets other AI apps list workspaces, look up a document and search.

1. In smart-rag, open **Settings > Account** and create a personal API token.
2. Put it in `.env` as `NEXUSRAG_MCP_API_TOKEN` and run `docker compose up -d`.
3. In the other app, add the address above with the header `Authorization: Bearer <MCP_HTTP_TOKEN from .env>`.

</details>

## Security and privacy

- Everyone signs in, and people only see the workspaces and documents they were given.
- Repeated wrong passwords are blocked for a while, and changes are written to an activity log.
- Text inside documents is treated as untrusted, so hidden instructions in a file are less likely to mislead the assistant.
- Uploaded files are checked, and passwords and API keys found in documents are masked in answers.
- Never upload your `.env` file. Git already ignores it.
- **On Gemini's free plan, Google may use what you send to improve its products.** Use the paid plan for private documents ([Google's price page](https://ai.google.dev/gemini-api/docs/pricing)).

AI answers can be wrong. Check the linked source before you rely on one.

## Speed

On a 4-core laptop without a graphics card, an answer took about 11 to 20 seconds. When six people asked at the same moment, all six got an answer and the longest wait was 54 seconds. A 4-page PDF took from under 2 to about 6 minutes; the first file after a start is the slowest. The details, and a script to measure your own machine, are in [docs/PRODUCTION.md](docs/PRODUCTION.md#how-many-people-at-once).

## Development

| Folder | What is inside |
|---|---|
| `backend/` | API, document reading, search and AI (Python, FastAPI) |
| `frontend/` | Website (React, TypeScript, Vite) |
| `mcp-server/` | MCP server for other AI apps (TypeScript) |
| `ops/` | Passwords, backups, monitoring, https and load test |
| `docs/` | Guide for real use, and the original design notes |

To work on the code without rebuilding Docker each time (Python 3.10+, Node.js 18+ and pnpm):

```bash
./setup.sh     # once
./run_bk.sh    # backend, port 8080
./run_fe.sh    # website, port 5174 (in a second terminal)
```

Run the tests:

```bash
cd backend && pip install -r requirements-test.txt && pytest
cd frontend && pnpm install && pnpm test
```

Some backend tests need a PostgreSQL database in `TEST_DATABASE_URL` and are skipped without one.

## Credits and license

smart-rag is based on **[NexusRAG](https://github.com/LeDat98/NexusRAG) by Le Duc Dat**, who built the original search, chat and research features. This version adds a new design, a lighter setup for normal computers, and the parts for real use: login by default, backups, monitoring and https.

The original author's quality tests are in the [evaluation report](showcase/rag_evaluation_report.md). They were made with other models and settings, so expect different results here.

MIT License &copy; 2026 Le Duc Dat, as stated in the NexusRAG README.

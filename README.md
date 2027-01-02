<div align="center">

# smart-rag

**Ask questions about your documents and get answers you can check.**

### [Try the live demo](https://smart-rag-w7vy.onrender.com)

<sub>No sign-up. The demo is a light version with made-up sample documents.</sub>

<img src="docs/images/chat.jpg" alt="An answer in smart-rag with a chart, a table and links to its sources" width="100%"/>

</div>

## Watch it in 5 minutes

<a href="https://pritheevlingeswaran.github.io/rag/video/smart-rag-5min.mp4"><img src="docs/video/smart-rag-5min.jpg" alt="Play the 5-minute video about smart-rag" width="100%"/></a>

<sub>What it does, how it finds answers, and how it is built. With voice and subtitles. Music: Sascha Ende, [ende.app](https://ende.app) (CC BY 4.0).</sub>

## What it does

- **Answers with sources.** Every claim links to the passage it came from.
- **Reads many file types.** PDF, Word, PowerPoint, Excel, web pages, e-mail, images and more.
- **Searches three ways.** By meaning, by exact words, and through a knowledge graph.
- **Calculates and draws charts.** Numbers come from a real calculator tool.
- **Works for teams.** Login, separate workspaces, roles, spending limits and an activity log.
- **Runs with the AI you choose.** Google Gemini, Anthropic Claude, or local models with Ollama.

In a test of 62 questions, 56 were answered fully right ([details](docs/PRODUCTION.md#how-correct-are-the-answers)). In a search test of 101 questions, reranking raised how often hybrid search puts the right passage first from 85% to 91%, and to 93% with a larger model ([benchmark with baseline](backend/eval/retrieval/README.md)).

## How it works

```mermaid
flowchart TD
    You([You]) --> Web[Website<br/>React]
    Web --> API[Backend<br/>FastAPI]
    API -- new documents --> Worker[Worker<br/>reads documents]
    API & Worker --> Data[(PostgreSQL, ChromaDB,<br/>knowledge graph)]
    API & Worker --> LLM[Gemini, Claude<br/>or Ollama]
```

Search finds the passages that could help, a second model puts the best ones first, and the AI writes the answer from them.

**Built with** Python, FastAPI, PostgreSQL, ChromaDB, LightRAG, React, TypeScript and Docker, with automatic tests, daily backups and monitoring.

## Quick start

You need [Docker](https://www.docker.com/products/docker-desktop/), [Git](https://git-scm.com/downloads), a free [Gemini API key](https://aistudio.google.com/apikey), and about 8 GB of memory and 20 GB of disk space. On Windows, use **Git Bash**.

```bash
git clone https://github.com/PritheevLingeswaran/rag.git
cd rag
sh ops/init-env.sh      # creates .env with strong passwords
```

Put your key after `GOOGLE_AI_API_KEY=` in `.env`, then start it:

```bash
docker compose up -d
```

Open http://localhost:5174 and create your account. The first start downloads about 3 GB of AI models, so it takes a while.

> On Gemini's free plan, Google may use what you send to improve its products. Don't use it for private documents.

## Guides

| Guide | What is inside |
|---|---|
| [Settings and development](docs/SETUP.md) | Claude, Ollama, other AI apps, tests |
| [Running it for real](docs/PRODUCTION.md) | Backups, accounts, servers, speed |
| [The live demo](docs/DEMO.md) | Put your own free demo online |

---

Designed, customised and maintained by **Pritheev Lingeswaran**.

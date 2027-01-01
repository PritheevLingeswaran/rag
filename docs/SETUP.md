# Settings and development

For the first start, see the [README](../README.md#quick-start).

## Settings

Settings are in `.env`. After a change, run `docker compose up -d`. These are the most useful ones; [`.env.example`](../.env.example) explains many more.

| Setting | Default | What it does |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini`, `anthropic` or `ollama` |
| `GOOGLE_AI_API_KEY` | | Key for Gemini |
| `LLM_MODEL_FAST` | `gemini-3.5-flash-lite` | Gemini model |
| `ANTHROPIC_API_KEY` | | Key for Claude; also turns on Deep Research |
| `OLLAMA_MODEL` | `gemma3:12b` | Local model |
| `KG_EMBEDDING_PROVIDER` | `gemini` | `sentence_transformers` keeps the knowledge graph local |
| `BACKUP_DIR` | `./backups` | Where the daily backups go |

## Use Claude instead of Gemini

```bash
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your-key
ANTHROPIC_MODEL=claude-sonnet-5-5

# Claude cannot create the knowledge graph's search data, so do that locally
KG_EMBEDDING_PROVIDER=sentence_transformers
KG_EMBEDDING_MODEL=BAAI/bge-m3
KG_EMBEDDING_DIMENSION=1024
```

## Use local models with Ollama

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

## Connect Cursor, Claude Desktop or another MCP client

smart-rag has its own MCP server at `http://localhost:8001/mcp`. It lets other AI apps list workspaces, look up a document and search.

1. In smart-rag, open **Settings > Account** and create a personal API token.
2. In `.env`, find the line with `MCP_API_TOKEN=`, remove the `#` in front, put the token after the `=`, and run `docker compose up -d`.
3. In the other app, add the address above with the header `Authorization: Bearer <MCP_HTTP_TOKEN from .env>`.

## What happens inside

<table>
<tr>
<td width="50%"><img src="images/new-chat.jpg" alt="New chat page with suggested questions"/><br/><sub>A new chat suggests questions your documents can answer.</sub></td>
<td width="50%"><img src="images/documents.jpg" alt="Documents page with the status of each file"/><br/><sub>Each file shows if it is ready, or why it failed.</sub></td>
</tr>
</table>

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

## Security and privacy

- Everyone signs in, and people only see the workspaces and documents they were given.
- Repeated wrong passwords are blocked for a while, and changes are written to an activity log.
- Text inside documents is treated as untrusted, so hidden instructions in a file are less likely to mislead the assistant.
- Uploaded files are checked, and passwords and API keys found in documents are masked in answers.
- Never upload your `.env` file. Git already ignores it.
- **On Gemini's free plan, Google may use what you send to improve its products.** Use the paid plan for private documents ([Google's price page](https://ai.google.dev/gemini-api/docs/pricing)).

## Working on the code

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

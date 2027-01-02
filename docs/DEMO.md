# The live demo (free, for a portfolio or résumé)

A small public version of smart-rag. Visitors press **Try the demo** and ask questions about three made-up companies. No sign-up, no credit card, no cost.

| | |
|---|---|
| **App** | [Render](https://render.com), free plan |
| **Data** | [Neon](https://neon.com), free plan (1 GB) |
| **AI** | Your Gemini key, free plan |

## Put it online

**1. Create the database**

1. Sign in at [console.neon.tech](https://console.neon.tech) and create a project. Name: `smart-rag`. Region: the one closest to you.
2. Press **Connect** and copy the connection string. It starts with `postgresql://`. Keep it secret: it contains the password.

**2. Create the app**

1. Sign in at [dashboard.render.com](https://dashboard.render.com), then **New > Blueprint**.
2. Choose this repository. Render finds `render.yaml` by itself.
3. Render asks for two values:
   - `DATABASE_URL`: the connection string from Neon
   - `GOOGLE_AI_API_KEY`: a Gemini key. Make [a separate one](https://aistudio.google.com/apikey) in a new project, so visitors cannot use up the requests of your own app.
4. Press **Deploy Blueprint** and wait about 10 to 15 minutes.

The address is at the top of the page, for example `https://smart-rag.onrender.com`. The sample documents are read during the first minutes.

**3. Keep it awake (recommended)**

Render puts a free app to sleep after 15 minutes without visitors, and the next visitor waits about a minute. A free monitor such as [UptimeRobot](https://uptimerobot.com) prevents that: add an **HTTP(s)** monitor for `https://<your address>/live`, every 5 or 10 minutes.

Use exactly `/live`. It does not touch the database, so Neon can sleep and its free hours last. One app that is always awake uses about 744 of Render's 750 free hours a month, so keep only one free app in that account.

## What visitors can do

- Read the sample documents, ask questions and open the sources. They cannot upload, change or delete anything.
- Each visitor has an own guest account and does not see the others. It is deleted, with its chats, after a day.
- 15 questions a day per visitor, 100 for all together. Change them on Render under **Environment**: `SMARTRAG_DEMO_QUESTIONS_PER_VISITOR` and `SMARTRAG_DEMO_QUESTIONS_PER_DAY`.

To sign in yourself, add `SMARTRAG_ADMIN_EMAIL` and `SMARTRAG_ADMIN_PASSWORD` (at least 10 characters, letters and digits) there and use **Owner sign-in**. Do not add private documents: free Gemini may use what it is sent to improve Google's products.

## Other sample documents

Put Markdown files into `backend/eval/corpus/` and change `FILES` and `STARTERS` in [`backend/app/services/demo.py`](../backend/app/services/demo.py).

## What the light version leaves out

Scanned pages, Word and PowerPoint files, the knowledge graph, and sorting the search results with a second model. Google makes the search vectors, and they are kept in Postgres instead of ChromaDB. The full version runs with `docker compose` as described in the [README](../README.md).

## Try it on your own computer

```bash
docker build -f Dockerfile.light -t smart-rag-light .
docker run --rm -p 8090:8080 -e SMARTRAG_DEMO=true -e SMARTRAG_SECRET_KEY=<32 or more random characters> \
  -e DATABASE_URL=<postgres address> -e GOOGLE_AI_API_KEY=<key> smart-rag-light
```

Updates go online only when you press **Manual Deploy** on Render.

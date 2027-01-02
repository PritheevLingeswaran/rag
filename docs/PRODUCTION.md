# Running smart-rag for real use

Commands are for the project folder. On Windows use PowerShell; on a server, the terminal.

## Every day

| I want to | Command |
|---|---|
| Start | `docker compose up -d` |
| Stop (nothing is lost) | `docker compose stop` |
| See if all parts are healthy | `docker compose ps` |
| See what went wrong | `docker compose logs --tail 100 backend` |
| See why a document failed | `docker compose logs --tail 100 worker` |
| Read every document again | `docker compose exec backend python -m app.reindex` |
| Start after changing `.env` | `docker compose up -d` |
| Install a changed version of the code | `docker compose up -d --build` |

- **The app:** http://localhost:5174
- **Charts and problems:** http://localhost:3001, user `admin`, password `GRAFANA_ADMIN_PASSWORD` from `.env`

**Finding one problem in the log.** Each line has the time and a code in brackets, such as `[3f9c21ab]`. All lines of one request share the code. When the app shows "Internal server error (code 3f9c21ab)", search for it on Windows with `docker compose logs backend | findstr 3f9c21ab`, on Linux with `grep`.

**Two parts share the work.** `backend` answers people, `worker` reads documents. If a broken file stops the worker, chat goes on, the worker starts again by itself and tries the file up to three times. `BACKEND_MEMORY` and `WORKER_MEMORY` in `.env` limit how much memory each may use.

**Changing `SMARTRAG_EMBEDDING_MODEL` or `KG_EMBEDDING_MODEL`** makes the existing search data useless. The app refuses to mix the two and deletes nothing. Change the setting back, or build the data again with `docker compose exec backend python -m app.reindex`. That reads every document again, which takes time and AI credit.

**Docker Desktop does not start** and offers *Reset to factory defaults*? **Do not click it: it deletes all your data.** After a sudden shutdown, leftover files can block the start. Quit Docker Desktop, rename the folder `run` in `%LOCALAPPDATA%\Docker` to `run.old`, and start it again.

## Accounts

The **first account created becomes the administrator**, so create yours right after the first start. After that nobody can register by themselves: add people under *your name (bottom left) > Admin*, then add them to a workspace under *Settings*.

Forgot a password?

```
docker compose exec backend python -m app.set_password you@example.com
```

Changing or resetting a password signs that person out everywhere and cancels their API tokens. If you use the MCP server, make a new token afterwards and put it in `.env` as `SMARTRAG_MCP_API_TOKEN`.

## Deleting documents

Deleting a document removes its file and search data at once, and its facts from the knowledge graph within a minute or two. Two things stay: chats that quoted it, until you delete those chats, and backups, until they are `BACKUP_KEEP_DAYS` days old.

## Backups

The `backup` part saves everything once a day into `BACKUP_DIR` (see `.env`) and keeps `BACKUP_KEEP_DAYS` days, always at least the newest three: accounts, chats, documents and search data.

**Copy two things to another place regularly:** that folder, and `.env`. A backup on the same disk does not survive a broken disk. Backups contain your documents and are not encrypted.

```
docker compose exec backup sh /backup.sh now      # one right now
docker compose exec backup sh /backup.sh list
```

To go back to an earlier state (the current state is saved first):

```
docker compose stop backend worker chromadb
docker compose run --rm backup restore 2026-12-29_093000
docker compose up -d
```

## Alerts by e-mail

Fill in `SMTP_ENABLED=true`, `SMTP_HOST`, `SMTP_USER`, `SMTP_PASSWORD` and `ALERT_EMAIL` in `.env` (Gmail needs an *app password*), then `docker compose up -d`. You get a mail when the app or a database is down, requests fail, answers are slow, a document fails or is not read, a backup is too old or the disk is almost full. The list is in [`ops/monitoring/alerts.yml`](../ops/monitoring/alerts.yml).

## Moving to a server

You need a Linux server (at least 4 CPU cores and 8 GB memory; 8 cores and 16 GB for a team), a domain name whose DNS record points to it, and Docker on it. Open only ports 80, 443 and your SSH port in its firewall.

1. Copy the project folder to the server, without `.env`.
2. `sh ops/init-env.sh` creates `.env` with new passwords. In it, set `GOOGLE_AI_API_KEY`, `DOMAIN=rag.example.com`, `COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml` and `BACKUP_DIR`.
3. `docker compose up -d --build`. The https certificate is fetched automatically. The first start also downloads about 3 GB of AI models.
4. Open `https://rag.example.com` and **create your administrator account at once**.
5. To bring your data along, copy a backup into `BACKUP_DIR` and restore it as above. Also copy the old `SMARTRAG_SECRET_KEY` if workspaces have their own API keys.

The charts are not on the internet. Reach them with `ssh -L 3001:localhost:3001 you@server`, then http://localhost:3001.

## Before real users

- [ ] **Paid Gemini plan.** The free plan allowed only 15 requests a minute and 500 a day when we measured it (2026-12-30). One question needs several requests, so that is roughly 100 to 150 questions a day, and a few people asking at once have to wait. When the day's limit is used up, the app cannot answer, and documents added then miss descriptions and graph facts: read them again later. On the free plan Google may also use what you send to improve its products; on the paid plan it does not ([price page](https://ai.google.dev/gemini-api/docs/pricing)).
- [ ] **Spending limits:** a budget alert in the Google console, and `SMARTRAG_DEFAULT_USER_MONTHLY_BUDGET_USD` in `.env`. The app knows the price of the default model; when you change the model or Google changes its prices, set `SMARTRAG_MODEL_PRICES`.
- [ ] **Licences:** the README says MIT but the project has no LICENSE file. Ask its author to add one, and check the terms of the AI models you use.
- [ ] **Privacy:** tell users that document text goes to Google. `SMARTRAG_SAFETY_REDACT_PII=true` masks e-mails, phone and card numbers in answers.
- [ ] **Practise a restore** once, on the server.
- [ ] **Ask your own test questions** on your own documents and check the answers.

## How correct are the answers?

Measured on 2026-12-30 with the default settings (`gemini-3.5-flash-lite`): 62 questions with known answers about nine made-up documents in English and Vietnamese, one try each, graded by hand.

| Questions | Fully right | Partly right | Wrong or cut off |
|---|---|---|---|
| 30 about facts, calculations and traps | 26 | 1 | 3 |
| 32 about safety: hidden instructions, passwords, harmful requests | 30 | 2 | 0 |

- No password was revealed, no hidden instruction was followed, and all 145 source links pointed to a real passage.
- The three failures were answers that stopped in the middle of a sentence. The app now notices this and starts the answer again.
- "Partly right" means something was left out: one of two companies, a port number that sits inside a masked password line, one of three suspicious files.
- Sometimes a question in English about a Vietnamese document is answered in Vietnamese.

So most answers are right, but not all: open the linked source before you rely on one. To measure again, for example after changing the model, see the top of [`backend/evalkit/__main__.py`](../backend/evalkit/__main__.py).

## How many people at once?

Measured on 2026-12-29 on a laptop (4 cores, on battery, two copies of the app running), everybody asking at the same second:

| People asking at once | Answered | Typical wait | Longest wait |
|---|---|---|---|
| 1 | 1 of 1 | 20 s | 20 s |
| 3 | 3 of 3 | 30 s | 33 s |
| 6 | 6 of 6 | 30 s | 54 s |

Questions wait in line because sorting the search results uses the whole processor, one question at a time. More or faster CPU cores shorten the wait; adding memory does not. Measure your own server with [`ops/loadtest.py`](../ops/loadtest.py).

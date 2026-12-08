# Free deployment: Render (free plan) + PostgreSQL (Neon free tier)

Result: a public `https://suchitra-ai.onrender.com` link (or similar), with no card needed (check each site's sign-up page, as their rules can change).

**How it works:** everything that must be kept lives in PostgreSQL: users, chats, tickets, the audit log, the policy text **and the search vectors**. Render's free plan wipes its own files on every restart, so nothing important is stored there. Your local `db.sqlite3` is only **read** during the copy and stays as your backup.

**Free-plan limits:** the app sleeps after about 15 minutes with no visitors. The next visitor waits about a minute while it wakes. Nothing is lost when it sleeps.

## 1. Create the PostgreSQL database (Neon)

1. Sign up at https://neon.tech and create a project. Pick a region near India, e.g. Singapore.
2. Open **Connect**, then copy the connection string. **Turn off "Connection pooling"**, so the address does *not* contain `-pooler`. It looks like:
   `postgresql://USER:PASSWORD@ep-xxxx.ap-southeast-1.aws.neon.tech/neondb?sslmode=require`

This string contains a password. Treat it like an API key: don't paste it into chats or commit it.

## 2. Copy your data into it (on your computer, once)

1. Stop `runserver`, so the data isn't changing while it's copied.
2. Add this line to `.env`:
   ```
   TRANSFER_TARGET_DATABASE_URL=postgresql://USER:PASSWORD@ep-xxxx.../neondb?sslmode=require
   ```
3. Run:
   ```bash
   python manage.py transfer_to_database
   ```
   It creates the tables, copies every user, chat, ticket and document, builds the search vectors in PostgreSQL, and prints a source → target count for each table. It refuses to run if the target already has users.
4. Remove the `TRANSFER_TARGET_DATABASE_URL` line from `.env` afterwards.

## 3. Deploy on Render

1. Push the code to GitHub. `.env` and `db.sqlite3` are git-ignored and are not pushed.
2. At https://render.com: **New → Blueprint**, then pick the repository. It reads `render.yaml`, which uses the free plan.
3. Fill in the two values it asks for:
   - **DATABASE_URL:** the same Neon connection string.
   - **GROQ_API_KEY:** a **new** Groq key. Rotate the old one, which was shared in a chat.
4. Click **Apply**. The first build takes about 5–10 minutes. Your link appears at the top of the service page.

## 4. Check

- `https://<your-service>.onrender.com/health/` should return `{"status": "ok", "database": "ok"}`.
- Sign in with an existing account and ask a question. It should answer with citations.

## Good to know

- **Database changes apply automatically on start** (`RUN_MIGRATIONS=true`), because the free plan has no shell.
- **Documents uploaded on Render keep working for answers** (their text and vectors are in PostgreSQL), but their files are wiped on restart, so **Re-index** only works for the bundled policy booklet. Add other important PDFs to the `data/` folder in the repository.
- **Indexing runs in the background and shows live progress** on the Documents page ("Embedding 120 of 245 chunks"). On the free plan's 0.1 CPU, the 107-page booklet takes about 10 minutes. While a document is re-indexed, Chat keeps answering from its previous index. If the server restarts mid-way (deploy, running out of memory, sleep), indexing restarts by itself when the server comes back. In the Render logs, look for `Indexing document`, `Indexed document … chunks`, `Resuming interrupted indexing` and any `Document … failed` line.
- **Your local app is unchanged.** Without `DATABASE_URL`, it still uses `db.sqlite3` and Chroma. Changes made on the live site don't flow back to `db.sqlite3`.
- **Free-tier limits to watch:** Neon's storage cap (far more than this app needs) and Render's monthly free hours. Check each dashboard.

*A paid alternative, Render Starter plus a persistent disk with SQLite (~US$7/month, card needed), is in the git history of this file.*

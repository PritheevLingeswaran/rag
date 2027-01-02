from pydantic_settings import BaseSettings
from pydantic import Field, field_validator
from functools import lru_cache
from pathlib import Path

# Find .env file - check project root first, fallback for Docker
_candidate = Path(__file__).resolve().parent.parent.parent.parent / ".env"
ENV_FILE = str(_candidate) if _candidate.exists() else ".env"


class Settings(BaseSettings):
    # App
    APP_NAME: str = "smart-rag"
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"

    # Base directory (backend folder)
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent

    # Database
    DATABASE_URL: str = Field(default="postgresql+asyncpg://postgres:postgres@localhost:5433/smartrag")

    @field_validator("DATABASE_URL")
    @classmethod
    def _hosted_database_url(cls, url: str) -> str:
        """Accept the address as hosts such as Neon and Render show it."""
        from sqlalchemy.engine import make_url

        u = make_url(url)
        if u.drivername in ("postgres", "postgresql"):
            u = u.set(drivername="postgresql+asyncpg")
        if "sslmode" in u.query or "channel_binding" in u.query:
            secure = u.query.get("sslmode", "disable") != "disable"
            u = u.difference_update_query(["sslmode", "channel_binding"])
            if secure:
                u = u.update_query_dict({"ssl": "require"})
        if u.host and u.host.endswith(".neon.tech"):
            # Neon's pooler does not support prepared statements and LISTEN
            u = u.set(host=u.host.replace("-pooler.", ".", 1))
        return u.render_as_string(hide_password=False)

    # LLM Provider: "gemini" | "ollama" | "anthropic"
    LLM_PROVIDER: str = Field(default="gemini")

    # Google AI
    GOOGLE_AI_API_KEY: str = Field(default="")

    # Ollama
    OLLAMA_HOST: str = Field(default="http://localhost:11434")
    OLLAMA_MODEL: str = Field(default="gemma3:12b")
    OLLAMA_ENABLE_THINKING: bool = Field(default=False)

    # Anthropic (Claude) — used when LLM_PROVIDER=anthropic
    ANTHROPIC_API_KEY: str = Field(default="")
    # e.g. claude-haiku-5-5 (fast, cheap) | claude-sonnet-5-5 | claude-opus-5-5
    ANTHROPIC_MODEL: str = Field(default="claude-sonnet-5-5")
    # Effort when thinking is enabled: "low" | "medium" | "high" | "xhigh" | "max"
    # (thinking off → "low"). Claude thinking is always adaptive.
    ANTHROPIC_EFFORT: str = Field(default="high")
    # Server-side refusal fallback (Sonnet 5.5 / Opus 5.5; Haiku has none)
    ANTHROPIC_ENABLE_FALLBACK: bool = Field(default=True)
    # Optional custom endpoint (proxy / gateway)
    ANTHROPIC_BASE_URL: str = Field(default="")

    # LLM (fast model for chat + KG extraction — used when provider=gemini)
    LLM_MODEL_FAST: str = Field(default="gemini-3.5-flash-lite")

    # Thinking level for Gemini 3.x+ models: "minimal" | "low" | "medium" | "high"
    # Gemini 2.5 uses thinking_budget_tokens instead (auto-detected)
    LLM_THINKING_LEVEL: str = Field(default="medium")

    # Max output tokens for LLM chat responses (includes thinking tokens)
    # Gemini 3.1 Flash-Lite supports up to 65536
    LLM_MAX_OUTPUT_TOKENS: int = Field(default=8192)

    # KG Embedding provider (can differ from LLM provider)
    KG_EMBEDDING_PROVIDER: str = Field(default="gemini")
    KG_EMBEDDING_MODEL: str = Field(default="gemini-embedding-001")
    KG_EMBEDDING_DIMENSION: int = Field(default=3072)
    # Seconds LightRAG waits per embedding call (local CPU models need more than 60s)
    SMARTRAG_KG_EMBEDDING_TIMEOUT: int = Field(default=300)

    # ChromaDB
    CHROMA_HOST: str = Field(default="localhost")
    CHROMA_PORT: int = Field(default=8002)

    # "chroma", or "postgres": no ChromaDB, for small installs (services/pg_vector_store.py)
    SMARTRAG_VECTOR_STORE: str = "chroma"

    # smart-rag Pipeline
    SMARTRAG_ENABLED: bool = True
    SMARTRAG_ENABLE_KG: bool = True
    SMARTRAG_ENABLE_IMAGE_EXTRACTION: bool = True
    SMARTRAG_ENABLE_IMAGE_CAPTIONING: bool = True
    SMARTRAG_ENABLE_TABLE_CAPTIONING: bool = True
    SMARTRAG_MAX_TABLE_MARKDOWN_CHARS: int = 8000
    SMARTRAG_CHUNK_MAX_TOKENS: int = 512
    SMARTRAG_KG_QUERY_TIMEOUT: float = 30.0
    SMARTRAG_KG_CHUNK_TOKEN_SIZE: int = 1200
    SMARTRAG_KG_LANGUAGE: str = "English"
    SMARTRAG_KG_ENTITY_TYPES: list[str] = [
        "Organization", "Person", "Product", "Location", "Event",
        "Financial_Metric", "Technology", "Date", "Regulation",
    ]
    SMARTRAG_DEFAULT_QUERY_MODE: str = "hybrid"
    SMARTRAG_DOCLING_IMAGES_SCALE: float = 2.0
    SMARTRAG_MAX_IMAGES_PER_DOC: int = 50
    SMARTRAG_ENABLE_FORMULA_ENRICHMENT: bool = True

    # Document Parser provider: "docling" (default), "marker" (lighter, better math)
    # or "light" (no AI models: the text of PDFs, no scanned pages)
    SMARTRAG_DOCUMENT_PARSER: str = "docling"
    SMARTRAG_MARKER_USE_LLM: bool = False

    # Processing timeout (minutes) — stale documents auto-recover to FAILED
    SMARTRAG_PROCESSING_TIMEOUT_MINUTES: int = 10

    # Hybrid retrieval: BM25 over Postgres full-text + vector, fused with RRF
    SMARTRAG_HYBRID_SEARCH: bool = True
    SMARTRAG_LEXICAL_PREFETCH: int = 20       # lexical candidates per query
    SMARTRAG_RRF_K: int = 60                  # reciprocal-rank-fusion constant
    SMARTRAG_MAX_QUERY_VARIANTS: int = 4      # main query + alternative phrasings
    SMARTRAG_QUERY_REWRITE: str = "auto"      # auto (follow-ups) | always | off — forced-search path
    SMARTRAG_SUGGESTIONS: bool = True        # grounded follow-up and starter questions (one extra model call per answer)
    SMARTRAG_FREQUENT_QUESTIONS: bool = True  # group asked questions by meaning (one short model call per new question)
    SMARTRAG_SKILLS: bool = True  # F3: offer skills to the chat agent (use_skill tool, /name)
    SMARTRAG_SKILL_SUGGESTIONS: bool = True  # F3.5: offer to make a skill from a lasting or repeated wish
    # F4: outside MCP servers (Streamable HTTP) whose tools the chat agent may call
    SMARTRAG_MCP: bool = True
    SMARTRAG_MCP_ALLOW_PRIVATE: bool = False  # allow http and private/loopback addresses (self-hosted, tests)
    SMARTRAG_MCP_TIMEOUT: float = 30.0        # seconds per call
    SMARTRAG_MCP_APPROVAL_WAIT: float = 120.0  # seconds a call waits for the user's approval
    # F5: public MCP Registry that admins may search for connectors ("" = off, e.g. installs without internet)
    SMARTRAG_MCP_REGISTRY_URL: str = "https://registry.modelcontextprotocol.io"
    SMARTRAG_MCP_REGISTRY_TIMEOUT: float = 5.0  # seconds per registry page

    # Contextual chunk enrichment at ingestion (one LLM call per chunk, document prompt-cached)
    SMARTRAG_CONTEXTUAL_CHUNKS: bool = False
    SMARTRAG_CONTEXTUAL_MODEL: str = ""       # e.g. claude-haiku-5-5; empty = chat model
    SMARTRAG_CONTEXTUAL_MAX_DOC_CHARS: int = 120_000
    SMARTRAG_CONTEXTUAL_CONCURRENCY: int = 4

    # Chat agent tools (L3). auto: full tool set (search, list_documents,
    # read_document, calculate) for Claude and Gemini, search only for Ollama.
    SMARTRAG_AGENT_TOOLS: str = "auto"        # auto | all | search
    SMARTRAG_AGENT_MAX_STEPS: int = 6         # model requests per chat turn (full tool set)
    # Default search mode of the full tool set: semantic | files | hybrid
    # (files = grep/glob/read_file over the workspace sandbox). Per request: search_mode.
    SMARTRAG_SEARCH_MODE: str = "hybrid"
    # faster-whisper model for audio/video transcription (optional dependency)
    SMARTRAG_WHISPER_MODEL: str = "small"

    # --- Security ---
    # Comma-separated API keys. When set, every /api request must send one as
    # "Authorization: Bearer <key>" or "X-API-Key: <key>". Empty = no auth (local use).
    SMARTRAG_API_KEYS: str = ""
    # Chat requests per minute per client (API key or IP); 0 disables.
    SMARTRAG_RATE_LIMIT_PER_MINUTE: int = 30
    # Also mask e-mail addresses, phone and card numbers in tool output and answers.
    SMARTRAG_SAFETY_REDACT_PII: bool = False

    # Written by the backup service; /metrics reports how old it is.
    SMARTRAG_BACKUP_STATUS_FILE: str = ""

    # --- Multi-user (L5) ---
    # "none": single-user, no login (every request acts as a local admin).
    # "required": every /api request needs a session (JWT), a personal API
    # token or a service key from SMARTRAG_API_KEYS; workspace roles and
    # document access rules apply.
    SMARTRAG_AUTH_MODE: str = "none"
    # Master secret: session signing, stored API-key encryption and OIDC state
    # are derived from it (HKDF). Required in "required" mode; 32+ random bytes.
    SMARTRAG_SECRET_KEY: str = ""
    SMARTRAG_SESSION_TTL_MINUTES: int = 720
    # Self-registration with e-mail + password. The first account can always
    # register and becomes admin; later accounts need this or an admin invite.
    SMARTRAG_ALLOW_SIGNUP: bool = False
    # OpenID Connect single sign-on (Google, Microsoft Entra ID, Keycloak, ...).
    SMARTRAG_OIDC_ISSUER: str = ""
    SMARTRAG_OIDC_CLIENT_ID: str = ""
    SMARTRAG_OIDC_CLIENT_SECRET: str = ""
    SMARTRAG_OIDC_REDIRECT_URI: str = ""      # https://<api>/api/v1/auth/oidc/callback
    SMARTRAG_OIDC_DISPLAY_NAME: str = "SSO"
    # Comma-separated e-mail domains allowed to sign in with OIDC; empty = any.
    SMARTRAG_OIDC_ALLOWED_DOMAINS: str = ""
    # New OIDC users are created on first sign-in (otherwise an admin must add them).
    SMARTRAG_OIDC_AUTO_CREATE_USERS: bool = True
    # Where the browser lands after an OIDC sign-in.
    SMARTRAG_FRONTEND_URL: str = "http://localhost:5174"
    # Audit-log retention; chat-history retention is set per workspace.
    SMARTRAG_AUDIT_RETENTION_DAYS: int = 365
    # Background purge of expired chat history / audit / usage rows
    SMARTRAG_RETENTION_ENABLED: bool = True
    SMARTRAG_RETENTION_INTERVAL_MINUTES: int = 60
    # Notifications (08 §11): read ones go after this many days, unread ones after three times as long
    SMARTRAG_NOTIFICATION_RETENTION_DAYS: int = 30

    # Deep Research (L6) — Claude only. A strong orchestrator (Sonnet 5.5 or
    # above) plans the research and writes the report; cheaper workers run the
    # sub-questions in parallel.
    SMARTRAG_RESEARCH_ENABLED: bool = True
    SMARTRAG_RESEARCH_ORCHESTRATOR_MODEL: str = "claude-sonnet-5-5"
    SMARTRAG_RESEARCH_WORKER_MODEL: str = "claude-haiku-5-5"
    SMARTRAG_RESEARCH_EFFORT: str = "high"          # orchestrator effort
    SMARTRAG_RESEARCH_MAX_PARALLEL: int = 4         # workers running at once
    SMARTRAG_RESEARCH_REPORT_MAX_TOKENS: int = 32000
    # Server-wide switches; each workspace owner must also opt in.
    SMARTRAG_WEB_SEARCH_ENABLED: bool = False
    SMARTRAG_WEB_SEARCH_MAX_USES: int = 5           # searches per web worker
    SMARTRAG_CODE_EXECUTION_ENABLED: bool = False
    SMARTRAG_CODE_EXECUTION_MAX_FILE_MB: int = 20
    # ```chart blocks in chat answers (rendered by the web UI)
    SMARTRAG_CHAT_CHARTS: bool = True
    # Monthly LLM spend limit per user in USD (0 = unlimited); per-user and
    # per-workspace overrides are stored in the database.
    SMARTRAG_DEFAULT_USER_MONTHLY_BUDGET_USD: float = 0.0
    # Share of a budget at which chats carry a warning.
    SMARTRAG_BUDGET_WARN_RATIO: float = 0.8
    # Share of a budget from which the chat shows a quiet notice.
    SMARTRAG_BUDGET_NOTICE_RATIO: float = 0.5
    # What a used-up user budget does: "block" (402) or "warn" (answer, keep
    # warning). Workspace budgets have their own setting (budget_action).
    SMARTRAG_BUDGET_ACTION: str = "block"
    # Extra or corrected model prices, JSON keyed by model name: USD per
    # million tokens {"input", "output", "cache_read"?, "cache_write"?,
    # "above"?: {"tokens", "input", "output"}} or "local" (no charge).
    # See app/services/llm/pricing.py.
    SMARTRAG_MODEL_PRICES: str = ""
    # Context window of models the provider cannot report, JSON
    # {"model": tokens}. Wins over the provider's own figure.
    SMARTRAG_MODEL_CONTEXT: str = ""

    # Folder with the built website: the API serves it itself, without nginx
    SMARTRAG_WEB_DIR: str = ""

    # --- Public demo (app/services/demo.py) ---
    # Visitors get in without an account: they read the sample documents and
    # ask questions, and nothing else. Their data goes after a day.
    SMARTRAG_DEMO: bool = False
    SMARTRAG_DEMO_QUESTIONS_PER_VISITOR: int = 15   # a day
    SMARTRAG_DEMO_QUESTIONS_PER_DAY: int = 100      # all visitors together
    # The demo's administrator, made at start-up. Without a password nobody can
    # sign in as it.
    SMARTRAG_ADMIN_EMAIL: str = ""
    SMARTRAG_ADMIN_PASSWORD: str = ""

    # --- Connectors (L4) ---
    # Server directories that folder connectors may read (comma-separated).
    # Empty = folder connectors disabled.
    SMARTRAG_CONNECTOR_ROOTS: str = ""
    # Web connectors refuse private / loopback addresses unless this is true.
    SMARTRAG_CONNECTOR_ALLOW_PRIVATE_URLS: bool = False
    SMARTRAG_CONNECTOR_MAX_PAGES: int = 200
    SMARTRAG_CONNECTOR_SCHEDULER_ENABLED: bool = True

    # Durable ingestion queue (Postgres-backed; see services/ingestion_queue.py)
    SMARTRAG_INGESTION_WORKER_ENABLED: bool = True   # run a worker inside the API process
    SMARTRAG_INGESTION_CONCURRENCY: int = 1          # jobs processed in parallel per worker
    SMARTRAG_INGESTION_MAX_ATTEMPTS: int = 3
    SMARTRAG_INGESTION_RETRY_BASE_SECONDS: int = 30  # backoff: base * 2^(attempt-1)
    SMARTRAG_INGESTION_JOB_TIMEOUT_MINUTES: int = 60
    SMARTRAG_INGESTION_HEARTBEAT_SECONDS: int = 15
    SMARTRAG_INGESTION_STALE_SECONDS: int = 120      # running job w/o heartbeat → requeued
    SMARTRAG_INGESTION_POLL_SECONDS: float = 2.0

    # Pre-ingestion Deduplication
    SMARTRAG_DEDUP_ENABLED: bool = True
    SMARTRAG_DEDUP_MIN_CHUNK_LENGTH: int = 50       # min meaningful chars
    SMARTRAG_DEDUP_NEAR_THRESHOLD: float = 0.85     # Jaccard similarity cutoff

    # smart-rag Retrieval Quality
    SMARTRAG_EMBEDDING_MODEL: str = "BAAI/bge-m3"
    # Empty = no reranking, for small servers
    SMARTRAG_RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    # Load the embedder and reranker in the background at start-up (app/services/warmup.py)
    SMARTRAG_WARM_MODELS: bool = True
    SMARTRAG_VECTOR_PREFETCH: int = 20
    SMARTRAG_RERANKER_TOP_K: int = 8
    SMARTRAG_MIN_RELEVANCE_SCORE: float = 0.15

    # CORS
    CORS_ORIGINS: list[str] = ["http://localhost:5174", "http://localhost:3000"]

    @property
    def active_llm_model(self) -> str:
        """Model name of the active LLM provider (for logs / UI)."""
        provider = self.LLM_PROVIDER.lower()
        if provider == "ollama":
            return self.OLLAMA_MODEL
        if provider == "anthropic":
            return self.ANTHROPIC_MODEL
        return self.LLM_MODEL_FAST

    model_config = {
        "env_file": str(ENV_FILE),
        "env_file_encoding": "utf-8",
        "extra": "ignore"
    }


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

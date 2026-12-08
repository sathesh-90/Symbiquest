"""
Settings for Suchitra.ai.

Every secret or environment-specific value is read from environment variables
(a local `.env` file during development). See `.env.example` for the full list.
"""
import os
import sys
from pathlib import Path

import dj_database_url
from django.core.exceptions import ImproperlyConfigured
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

TESTING = len(sys.argv) > 1 and sys.argv[1] == "test"


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def env_list(name: str, default: str = "") -> list[str]:
    return [item.strip() for item in os.environ.get(name, default).split(",") if item.strip()]


# --- Core -------------------------------------------------------------------
DEBUG = env_bool("DEBUG", False)
SECRET_KEY = env("SECRET_KEY")
if not SECRET_KEY:
    if DEBUG or TESTING:
        SECRET_KEY = "insecure-development-key-do-not-use-in-production"
    else:
        raise ImproperlyConfigured("SECRET_KEY must be set when DEBUG is off.")

ALLOWED_HOSTS = env_list("ALLOWED_HOSTS", "localhost,127.0.0.1")
CSRF_TRUSTED_ORIGINS = env_list("CSRF_TRUSTED_ORIGINS")
RENDER_EXTERNAL_HOSTNAME = env("RENDER_EXTERNAL_HOSTNAME")
if RENDER_EXTERNAL_HOSTNAME:
    ALLOWED_HOSTS.append(RENDER_EXTERNAL_HOSTNAME)
    CSRF_TRUSTED_ORIGINS.append(f"https://{RENDER_EXTERNAL_HOSTNAME}")

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "rest_framework",
    "accounts",
    "documents",
    "assistant",
    "support",
]

MIDDLEWARE = [
    "config.middleware.HealthCheckMiddleware",  # first: platform probes skip host/HTTPS checks
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"
WSGI_APPLICATION = "config.wsgi.application"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

# SQLite locally; set DATABASE_URL to a PostgreSQL URL in production.
DATABASES = {
    "default": dj_database_url.config(
        default=f"sqlite:///{BASE_DIR / 'db.sqlite3'}",
        conn_max_age=600,
        conn_health_checks=True,  # hosted Postgres (Neon, Supabase) closes idle connections
    )
}
if DATABASES["default"]["ENGINE"] == "django.db.backends.sqlite3":
    # Requests and background indexing write from several threads: wait for the lock instead of
    # failing with "database is locked", and take it up front so transactions never deadlock.
    DATABASES["default"].setdefault("OPTIONS", {}).update({"timeout": 20, "transaction_mode": "IMMEDIATE"})
# Only for `manage.py transfer_to_database`: the database your data is copied INTO.
# Never used by the running app, and never added during tests.
TRANSFER_TARGET_DATABASE_URL = env("TRANSFER_TARGET_DATABASE_URL")
if TRANSFER_TARGET_DATABASE_URL and not TESTING:
    DATABASES["target"] = dj_database_url.parse(TRANSFER_TARGET_DATABASE_URL, conn_max_age=0)

AUTH_USER_MODEL = "accounts.User"
AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator", "OPTIONS": {"min_length": 8}},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]
LOGIN_URL = "accounts:login"
LOGIN_REDIRECT_URL = "assistant:chat"
LOGOUT_REDIRECT_URL = "landing"
LOGIN_FAILURE_LIMIT = env_int("LOGIN_FAILURE_LIMIT", 5)
LOGIN_LOCKOUT_SECONDS = env_int("LOGIN_LOCKOUT_SECONDS", 900)

LANGUAGE_CODE = "en-us"
TIME_ZONE = env("TIME_ZONE", "Asia/Kolkata")
USE_I18N = True
USE_TZ = True
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# --- Static and uploaded files ---------------------------------------------
STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
STATICFILES_DIRS = [BASE_DIR / "static"]
# Uploaded documents are private: MEDIA_ROOT is never served over HTTP.
# In production, point MEDIA_ROOT at a persistent disk.
MEDIA_ROOT = Path(env("MEDIA_ROOT", str(BASE_DIR / "media")))
MEDIA_URL = "/media/"
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {
        "BACKEND": (
            "django.contrib.staticfiles.storage.StaticFilesStorage"
            if DEBUG or TESTING
            else "whitenoise.storage.CompressedManifestStaticFilesStorage"
        )
    },
}

# --- Document processing ----------------------------------------------------
MAX_UPLOAD_MB = env_int("MAX_UPLOAD_MB", 25)
MAX_PDF_PAGES = env_int("MAX_PDF_PAGES", 1500)
OCR_ENABLED = env_bool("OCR_ENABLED", False)  # needs Tesseract installed
OCR_LANGUAGE = env("OCR_LANGUAGE", "eng")
DOCUMENT_PROCESSING_ASYNC = env_bool("DOCUMENT_PROCESSING_ASYNC", True) and not TESTING

# --- Retrieval-Augmented Generation ------------------------------------------
RAG = {
    "CHUNK_SIZE": env_int("RAG_CHUNK_SIZE", 900),
    "CHUNK_OVERLAP": env_int("RAG_CHUNK_OVERLAP", 150),
    "TOP_K": env_int("RAG_TOP_K", 6),
    # Unset = the embedding model's own default (OpenAI 0.30, local MiniLM 0.25).
    "SIMILARITY_THRESHOLD": env_float("RAG_SIMILARITY_THRESHOLD", 0) if env("RAG_SIMILARITY_THRESHOLD") else None,
    "MIN_EVIDENCE_CHUNKS": env_int("RAG_MIN_EVIDENCE_CHUNKS", 1),
    "MAX_QUESTION_CHARS": env_int("RAG_MAX_QUESTION_CHARS", 1000),
    "HISTORY_MESSAGES": env_int("RAG_HISTORY_MESSAGES", 4),
}
# chroma = files in CHROMA_DIR (local default) | database = inside DATABASE_URL (hosts with no disk)
VECTOR_STORE_BACKEND = "memory" if TESTING else env("VECTOR_STORE_BACKEND", "chroma")
CHROMA_DIR = Path(env("CHROMA_DIR", str(BASE_DIR / "chroma_data")))
CHROMA_COLLECTION = env("CHROMA_COLLECTION", "policy_chunks")

# Chat: auto | openai | groq.  Embeddings: auto | openai | local.  Tests never call a real API.
# "auto" prefers OpenAI when OPENAI_API_KEY is set, otherwise Groq chat + local embeddings.
LLM_PROVIDER = "fake" if TESTING else env("LLM_PROVIDER", "auto")
EMBEDDING_PROVIDER = "fake" if TESTING else env("EMBEDDING_PROVIDER", "auto")
OPENAI_API_KEY = env("OPENAI_API_KEY")
OPENAI_CHAT_MODEL = env("OPENAI_CHAT_MODEL", "gpt-4o-mini")
OPENAI_EMBEDDING_MODEL = env("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
GROQ_API_KEY = env("GROQ_API_KEY")
GROQ_CHAT_MODEL = env("GROQ_CHAT_MODEL", "openai/gpt-oss-120b")
GROQ_BASE_URL = env("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
# For reasoning models (gpt-oss, qwen3): low | medium | high. Empty for non-reasoning models.
GROQ_REASONING_EFFORT = env("GROQ_REASONING_EFFORT", "low")
# Empty string = let the model decide. OPENAI_TEMPERATURE is accepted for older .env files.
LLM_TEMPERATURE = env("LLM_TEMPERATURE", env("OPENAI_TEMPERATURE", "0"))
LLM_TIMEOUT_SECONDS = env_int("LLM_TIMEOUT_SECONDS", 60)

# Optional external integrations
TAVILY_API_KEY = env("TAVILY_API_KEY")

# --- Email ------------------------------------------------------------------
EMAIL_BACKEND = env("EMAIL_BACKEND", "django.core.mail.backends.console.EmailBackend")
EMAIL_HOST = env("EMAIL_HOST")
EMAIL_PORT = env_int("EMAIL_PORT", 587)
EMAIL_HOST_USER = env("EMAIL_HOST_USER")
EMAIL_HOST_PASSWORD = env("EMAIL_HOST_PASSWORD")
EMAIL_USE_TLS = env_bool("EMAIL_USE_TLS", True)
DEFAULT_FROM_EMAIL = env("DEFAULT_FROM_EMAIL", "Suchitra.ai <no-reply@localhost>")
SUPPORT_FALLBACK_EMAIL = env("SUPPORT_FALLBACK_EMAIL")

# --- REST API ---------------------------------------------------------------
REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": ["rest_framework.authentication.SessionAuthentication"],
    "DEFAULT_PERMISSION_CLASSES": ["rest_framework.permissions.IsAuthenticated"],
    "DEFAULT_RENDERER_CLASSES": ["rest_framework.renderers.JSONRenderer"],
    "DEFAULT_THROTTLE_CLASSES": [
        "rest_framework.throttling.UserRateThrottle",
        "rest_framework.throttling.ScopedRateThrottle",
    ],
    "DEFAULT_THROTTLE_RATES": {
        "user": env("THROTTLE_USER", "240/min"),
        "chat": env("THROTTLE_CHAT", "15/min"),
        "upload": env("THROTTLE_UPLOAD", "60/hour"),
        "tools": env("THROTTLE_TOOLS", "10/min"),
    },
}

# --- Security (production) --------------------------------------------------
SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "same-origin"
X_FRAME_OPTIONS = "DENY"
CSRF_COOKIE_HTTPONLY = True  # the token is read from a <meta> tag, not the cookie
# USE_HTTPS=false is only for running without TLS (e.g. Docker on http://localhost):
# otherwise browsers drop the secure-only cookies and login silently fails.
USE_HTTPS = env_bool("USE_HTTPS", True)
if not DEBUG and not TESTING:
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
    SECURE_SSL_REDIRECT = USE_HTTPS and env_bool("SECURE_SSL_REDIRECT", True)
    SECURE_REDIRECT_EXEMPT = [r"^health/$"]
    SESSION_COOKIE_SECURE = USE_HTTPS
    CSRF_COOKIE_SECURE = USE_HTTPS
    SECURE_HSTS_SECONDS = env_int("SECURE_HSTS_SECONDS", 3600) if USE_HTTPS else 0
    SECURE_HSTS_INCLUDE_SUBDOMAINS = USE_HTTPS

# --- Logging ----------------------------------------------------------------
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {"plain": {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"}},
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "plain"}},
    "root": {"handlers": ["console"], "level": "WARNING"},
    "loggers": {
        "suchitra": {"handlers": ["console"], "level": env("LOG_LEVEL", "INFO"), "propagate": False},
        "django.request": {"handlers": ["console"], "level": "WARNING", "propagate": False},
    },
}

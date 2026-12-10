"""
LLM API Proxy - Main Entry Point

A FastAPI-based gateway that routes LLM API requests through multiple
providers with automatic fallback and credential rotation.

Features:
- Virtual models with automatic fallback chains
- Multi-provider support (Groq, Gemini, G4F, etc.)
- Free-tier operation by default
- OAuth credential management for CLI-based providers
- Request logging and telemetry

Usage:
    python main.py                           # Interactive TUI launcher
    python main.py --host 0.0.0.0 --port 8000  # Direct server start
    python main.py --add-credential          # OAuth credential tool
    python main.py --enable-request-logging  # With debug logging

Environment Variables:
    PROXY_API_KEY: Authentication key for the proxy (optional)
    GROQ_API_KEY_N: Groq API keys (N=1,2,3...)
    GEMINI_API_KEY_N: Gemini API keys (optional)
    LOG_LEVEL: Logging verbosity (default: INFO)

See AGENTS.md and docs/ for more documentation.
"""

import time

# Phase 1: Minimal imports for arg parsing and TUI
import asyncio
import os
from pathlib import Path
import sys
import uuid
import argparse
import logging

# --- Argument Parsing (BEFORE heavy imports) ---
parser = argparse.ArgumentParser(description="API Key Proxy Server")
parser.add_argument(
    "--host", type=str, default="0.0.0.0", help="Host to bind the server to."
)
parser.add_argument("--port", type=int, default=8000, help="Port to run the server on.")
parser.add_argument(
    "--fd",
    type=int,
    default=None,
    help="Bind to an inherited listening socket fd (systemd socket activation)"
    " instead of host/port. Requires LISTEN_FDS from the llm-gateway.socket unit (#901).",
)
parser.add_argument(
    "--enable-request-logging", action="store_true", help="Enable request logging."
)
parser.add_argument(
    "--add-credential",
    action="store_true",
    help="Launch the interactive tool to add a new OAuth credential.",
)
args, _ = parser.parse_known_args()

# Add the 'src' directory to the Python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

# Check if we should launch TUI (no arguments = TUI mode)
if __name__ == "__main__":
    if len(sys.argv) == 1:
        # TUI MODE - Load ONLY what's needed for the launcher (fast path!)
        from proxy_app.launcher_tui import run_launcher_tui

        run_launcher_tui()
        # Launcher modifies sys.argv and returns, or exits if user chose Exit
        # If we get here, user chose "Run Proxy" and sys.argv is modified
        # Re-parse arguments with modified sys.argv
        args = parser.parse_args()

    # Check if credential tool mode (also doesn't need heavy proxy imports)
    if args.add_credential:
        from rotator_library.credential_tool import run_credential_tool

        run_credential_tool()
        sys.exit(0)


# If we get here, we're ACTUALLY running the proxy - NOW show startup messages and start timer
_start_time = time.time()

# Load all .env files from root folder (main .env first, then any additional *.env files)
from dotenv import load_dotenv
from glob import glob

# Get the application root directory (EXE dir if frozen, else CWD)
# Inlined here to avoid triggering heavy rotator_library imports before loading screen
if getattr(sys, "frozen", False):
    _root_dir = Path(sys.executable).parent
else:
    _root_dir = Path.cwd()

# Load main .env first
load_dotenv(_root_dir / ".env")

# Load any additional .env files (e.g., antigravity_all_combined.env, gemini_cli_all_combined.env)
_env_files_found = list(_root_dir.glob("*.env"))
for _env_file in sorted(_root_dir.glob("*.env")):
    if _env_file.name != ".env":  # Skip main .env (already loaded)
        load_dotenv(_env_file, override=False)  # Don't override existing values

# Log discovered .env files for deployment verification
if _env_files_found:
    _env_names = [_ef.name for _ef in _env_files_found]
    print(f"📁 Loaded {len(_env_files_found)} .env file(s): {', '.join(_env_names)}")

# Get proxy API key for display
proxy_api_key = os.getenv("PROXY_API_KEY")
if proxy_api_key:
    # Mask the API key for security - only show first/last 4 chars
    masked_key = (
        f"{proxy_api_key[:4]}...{proxy_api_key[-4:]}"
        if len(proxy_api_key) > 8
        else "****"
    )
    key_display = f"✓ {masked_key}"
else:
    key_display = "✗ Not Set (INSECURE - anyone can access!)"

# Phase 2: Load Rich for loading spinner (lightweight)
from rich.console import Console

_console = Console()

# Phase 3: Heavy dependencies with granular loading messages
print("  → Loading FastAPI framework...")
with _console.status("[dim]Loading FastAPI framework...", spinner="dots"):
    from contextlib import asynccontextmanager
    from fastapi import FastAPI, Request, HTTPException, Depends
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import StreamingResponse, JSONResponse
    from fastapi.security import APIKeyHeader

print("  → Loading core dependencies...")
with _console.status("[dim]Loading core dependencies...", spinner="dots"):
    import colorlog
    import json
    from typing import AsyncGenerator, Any, List, Optional, Union, Dict
    from pydantic import BaseModel, Field

    # --- Early Log Level Configuration ---
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)

print("  → Loading LiteLLM library...")
with _console.status("[dim]Loading LiteLLM library...", spinner="dots"):
    import litellm

    # Telemetry: register LiteLLM callback for TTFT/TPS capture
    try:
        from proxy_app.telemetry import TelemetryLogger, init_db
        init_db()
        litellm.callbacks = [TelemetryLogger()]
        print("  → Telemetry logger registered")
    except Exception as _e:
        print(f"  → Telemetry init failed: {_e}")

# Phase 4: Application imports with granular loading messages
print("  → Initializing proxy core...")
with _console.status("[dim]Initializing proxy core...", spinner="dots"):
    from rotator_library import RotatingClient
    from rotator_library.credential_manager import CredentialManager
    from rotator_library.background_refresher import BackgroundRefresher
    from rotator_library.model_info_service import init_model_info_service
    from proxy_app.request_logger import log_request_to_console
    from proxy_app.batch_manager import EmbeddingBatcher
    from proxy_app.detailed_logger import DetailedLogger

    # [NEW] Import RouterWrapper
    from proxy_app.router_wrapper import initialize_router, get_router

    # Client-safe HTTP error details (never echo upstream error text)
    from proxy_app.safe_errors import safe_error_detail

    # [NEW] Import HealthChecker
    from proxy_app.health_checker import HealthChecker

print("  → Discovering provider plugins...")
# Provider lazy loading happens during import, so time it here
_provider_start = time.time()
with _console.status("[dim]Discovering provider plugins...", spinner="dots"):
    from rotator_library import (
        PROVIDER_PLUGINS,
    )  # This triggers lazy load via __getattr__
_provider_time = time.time() - _provider_start

# Get count after import (without timing to avoid double-counting)
_plugin_count = len(PROVIDER_PLUGINS)


# --- Pydantic Models ---
class EmbeddingRequest(BaseModel):
    model: str
    input: Union[str, List[str]]
    input_type: Optional[str] = None
    dimensions: Optional[int] = None
    user: Optional[str] = None


class ModelCard(BaseModel):
    """Basic model card for minimal response."""

    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "Mirro-Proxy"


class ModelCapabilities(BaseModel):
    """Model capability flags."""

    tool_choice: bool = False
    function_calling: bool = False
    reasoning: bool = False
    vision: bool = False
    system_messages: bool = True
    prompt_caching: bool = False
    assistant_prefill: bool = False


class EnrichedModelCard(BaseModel):
    """Extended model card with pricing and capabilities."""

    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "unknown"
    # Pricing (optional - may not be available for all models)
    input_cost_per_token: Optional[float] = None
    output_cost_per_token: Optional[float] = None
    cache_read_input_token_cost: Optional[float] = None
    cache_creation_input_token_cost: Optional[float] = None
    # Limits (optional)
    max_input_tokens: Optional[int] = None
    max_output_tokens: Optional[int] = None
    context_window: Optional[int] = None
    # Capabilities
    mode: str = "chat"
    supported_modalities: List[str] = Field(default_factory=lambda: ["text"])
    supported_output_modalities: List[str] = Field(default_factory=lambda: ["text"])
    capabilities: Optional[ModelCapabilities] = None
    # Debug info (optional)
    _sources: Optional[List[str]] = None
    _match_type: Optional[str] = None

    class Config:
        extra = "allow"  # Allow extra fields from the service


class ModelList(BaseModel):
    """List of models response."""

    object: str = "list"
    data: List[ModelCard]


class EnrichedModelList(BaseModel):
    """List of enriched models with pricing and capabilities."""

    object: str = "list"
    data: List[EnrichedModelCard]


# Calculate total loading time
_elapsed = time.time() - _start_time
print(
    f"✓ Server ready in {_elapsed:.2f}s ({_plugin_count} providers discovered in {_provider_time:.2f}s)"
)

# Clear screen and reprint header for clean startup view
# This pushes loading messages up (still in scroll history) but shows a clean final screen
import os as _os_module

_os_module.system("cls" if _os_module.name == "nt" else "clear")

# Reprint header
print("━" * 70)
print(f"Starting proxy on {args.host}:{args.port}")
print(f"Proxy API Key: {key_display}")
print(f"GitHub: https://github.com/ons96/LLM-API-Key-Proxy")
print("━" * 70)
print(
    f"✓ Server ready in {_elapsed:.2f}s ({_plugin_count} providers discovered in {_provider_time:.2f}s)"
)


# Note: Debug logging will be added after logging configuration below

# --- Logging Configuration ---
# Import path utilities here (after loading screen) to avoid triggering heavy imports early
from rotator_library.utils.paths import get_logs_dir, get_data_file

LOG_DIR = get_logs_dir(_root_dir)

# Configure a console handler with color (INFO and above only, no DEBUG)
console_handler = colorlog.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
formatter = colorlog.ColoredFormatter(
    "%(log_color)s%(message)s",
    log_colors={
        "DEBUG": "cyan",
        "INFO": "green",
        "WARNING": "yellow",
        "ERROR": "red",
        "CRITICAL": "red,bg_white",
    },
)
console_handler.setFormatter(formatter)

# Configure a file handler for INFO-level logs and higher
info_file_handler = logging.FileHandler(LOG_DIR / "proxy.log", encoding="utf-8")
info_file_handler.setLevel(logging.INFO)
info_file_handler.setFormatter(
    logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
)

# Configure a dedicated file handler for all DEBUG-level logs
debug_file_handler = logging.FileHandler(LOG_DIR / "proxy_debug.log", encoding="utf-8")
debug_file_handler.setLevel(logging.DEBUG)
debug_file_handler.setFormatter(
    logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
)


# Create a filter to ensure the debug handler ONLY gets DEBUG messages from the rotator_library
class RotatorDebugFilter(logging.Filter):
    def filter(self, record):
        return record.levelno == logging.DEBUG and record.name.startswith(
            "rotator_library"
        )


debug_file_handler.addFilter(RotatorDebugFilter())

# Configure a console handler with color
console_handler = colorlog.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
formatter = colorlog.ColoredFormatter(
    "%(log_color)s%(message)s",
    log_colors={
        "DEBUG": "cyan",
        "INFO": "green",
        "WARNING": "yellow",
        "ERROR": "red",
        "CRITICAL": "red,bg_white",
    },
)
console_handler.setFormatter(formatter)


# Add a filter to prevent any LiteLLM logs from cluttering the console
class NoLiteLLMLogFilter(logging.Filter):
    def filter(self, record):
        return not record.name.startswith("LiteLLM")


console_handler.addFilter(NoLiteLLMLogFilter())

# Get the root logger and set it to DEBUG to capture all messages
root_logger = logging.getLogger()
root_logger.setLevel(logging.DEBUG)

# Add all handlers to the root logger
root_logger.addHandler(info_file_handler)
root_logger.addHandler(console_handler)
root_logger.addHandler(debug_file_handler)

# Silence other noisy loggers by setting their level higher than root
logging.getLogger("uvicorn").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

# Isolate LiteLLM's logger to prevent it from reaching the console.
# We will capture its logs via the logger_fn callback in the client instead.
litellm_logger = logging.getLogger("LiteLLM")
litellm_logger.handlers = []
litellm_logger.propagate = False

# Now that logging is configured, log the module load time to debug file only
logging.debug(f"Modules loaded in {_elapsed:.2f}s")

# Load environment variables from .env file
load_dotenv(_root_dir / ".env")

# --- Configuration ---
USE_EMBEDDING_BATCHER = False
ENABLE_REQUEST_LOGGING = args.enable_request_logging
if ENABLE_REQUEST_LOGGING:
    logging.info("Request logging is enabled.")
PROXY_API_KEY = os.getenv("PROXY_API_KEY")
# Note: PROXY_API_KEY validation moved to server startup to allow credential tool to run first

# Discover API keys from environment variables
api_keys = {}
for key, value in os.environ.items():
    if "_API_KEY" in key and key != "PROXY_API_KEY":
        provider = key.split("_API_KEY")[0].lower()
        if provider not in api_keys:
            api_keys[provider] = []
        api_keys[provider].append(value)

# Load model ignore lists from environment variables
ignore_models = {}
for key, value in os.environ.items():
    if key.startswith("IGNORE_MODELS_"):
        provider = key.replace("IGNORE_MODELS_", "").lower()
        models_to_ignore = [
            model.strip() for model in value.split(",") if model.strip()
        ]
        ignore_models[provider] = models_to_ignore
        logging.debug(
            f"Loaded ignore list for provider '{provider}': {models_to_ignore}"
        )

# Load model whitelist from environment variables
whitelist_models = {}
for key, value in os.environ.items():
    if key.startswith("WHITELIST_MODELS_"):
        provider = key.replace("WHITELIST_MODELS_", "").lower()
        models_to_whitelist = [
            model.strip() for model in value.split(",") if model.strip()
        ]
        whitelist_models[provider] = models_to_whitelist
        logging.debug(
            f"Loaded whitelist for provider '{provider}': {models_to_whitelist}"
        )

# Load max concurrent requests per key from environment variables
max_concurrent_requests_per_key = {}
for key, value in os.environ.items():
    if key.startswith("MAX_CONCURRENT_REQUESTS_PER_KEY_"):
        provider = key.replace("MAX_CONCURRENT_REQUESTS_PER_KEY_", "").lower()
        try:
            max_concurrent = int(value)
            if max_concurrent < 1:
                logging.warning(
                    f"Invalid max_concurrent value for provider '{provider}': {value}. Must be >= 1. Using default (1)."
                )
                max_concurrent = 1
            max_concurrent_requests_per_key[provider] = max_concurrent
            logging.debug(
                f"Loaded max concurrent requests for provider '{provider}': {max_concurrent}"
            )
        except ValueError:
            logging.warning(
                f"Invalid max_concurrent value for provider '{provider}': {value}. Using default (1)."
            )


# --- Lifespan Management ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage the RotatingClient's lifecycle with the app's lifespan."""
    # [MODIFIED] Perform skippable OAuth initialization at startup
    skip_oauth_init = os.getenv("SKIP_OAUTH_INIT_CHECK", "false").lower() == "true"

    # The CredentialManager now handles all discovery, including .env overrides.
    # We pass all environment variables to it for this purpose.
    cred_manager = CredentialManager(os.environ)
    oauth_credentials = cred_manager.discover_and_prepare()

    if not skip_oauth_init and oauth_credentials:
        logging.info("Starting OAuth credential validation and deduplication...")
        processed_emails = {}  # email -> {provider: path}
        credentials_to_initialize = {}  # provider -> [paths]
        final_oauth_credentials = {}

        # --- Pass 1: Pre-initialization Scan & Deduplication ---
        # logging.info("Pass 1: Scanning for existing metadata to find duplicates...")
        for provider, paths in oauth_credentials.items():
            if provider not in credentials_to_initialize:
                credentials_to_initialize[provider] = []
            for path in paths:
                # Skip env-based credentials (virtual paths) - they don't have metadata files
                if path.startswith("env://"):
                    credentials_to_initialize[provider].append(path)
                    continue

                try:
                    with open(path, "r") as f:
                        data = json.load(f)
                    metadata = data.get("_proxy_metadata", {})
                    email = metadata.get("email")

                    if email:
                        if email not in processed_emails:
                            processed_emails[email] = {}

                        if provider in processed_emails[email]:
                            original_path = processed_emails[email][provider]
                            logging.warning(
                                f"Duplicate for '{email}' on '{provider}' found in pre-scan: '{Path(path).name}'. Original: '{Path(original_path).name}'. Skipping."
                            )
                            continue
                        else:
                            processed_emails[email][provider] = path

                    credentials_to_initialize[provider].append(path)

                except (FileNotFoundError, json.JSONDecodeError) as e:
                    logging.warning(
                        f"Could not pre-read metadata from '{path}': {e}. Will process during initialization."
                    )
                    credentials_to_initialize[provider].append(path)

        # --- Pass 2: Parallel Initialization of Filtered Credentials ---
        # logging.info("Pass 2: Initializing unique credentials and performing final check...")
        async def process_credential(provider: str, path: str, provider_instance):
            """Process a single credential: initialize and fetch user info."""
            try:
                await provider_instance.initialize_token(path)

                if not hasattr(provider_instance, "get_user_info"):
                    return (provider, path, None, None)

                user_info = await provider_instance.get_user_info(path)
                email = user_info.get("email")
                return (provider, path, email, None)

            except Exception as e:
                logging.error(
                    f"Failed to process OAuth token for {provider} at '{path}': {e}"
                )
                return (provider, path, None, e)

        # Collect all tasks for parallel execution
        tasks = []
        for provider, paths in credentials_to_initialize.items():
            if not paths:
                continue

            provider_plugin_class = PROVIDER_PLUGINS.get(provider)
            if not provider_plugin_class:
                continue

            provider_instance = provider_plugin_class()

            for path in paths:
                tasks.append(process_credential(provider, path, provider_instance))

        # Execute all credential processing tasks in parallel
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # --- Pass 3: Sequential Deduplication and Final Assembly ---
        for result in results:
            # Handle exceptions from gather
            if isinstance(result, Exception):
                logging.error(f"Credential processing raised exception: {result}")
                continue

            if not isinstance(result, tuple):
                logging.error(f"Expected tuple from result, got {type(result)}")
                continue

            provider, path, email, error = result

            # Skip if there was an error
            if error:
                continue

            # If provider doesn't support get_user_info, add directly
            if email is None:
                if provider not in final_oauth_credentials:
                    final_oauth_credentials[provider] = []
                final_oauth_credentials[provider].append(path)
                continue

            # Handle empty email
            if not email:
                logging.warning(
                    f"Could not retrieve email for '{path}'. Treating as unique."
                )
                if provider not in final_oauth_credentials:
                    final_oauth_credentials[provider] = []
                final_oauth_credentials[provider].append(path)
                continue

            # Deduplication check
            if email not in processed_emails:
                processed_emails[email] = {}

            if (
                provider in processed_emails[email]
                and processed_emails[email][provider] != path
            ):
                original_path = processed_emails[email][provider]
                logging.warning(
                    f"Duplicate for '{email}' on '{provider}' found post-init: '{Path(path).name}'. Original: '{Path(original_path).name}'. Skipping."
                )
                continue
            else:
                processed_emails[email][provider] = path
                if provider not in final_oauth_credentials:
                    final_oauth_credentials[provider] = []
                final_oauth_credentials[provider].append(path)

                # Update metadata (skip for env-based credentials - they don't have files)
                if not path.startswith("env://"):
                    try:
                        with open(path, "r+") as f:
                            data = json.load(f)
                            metadata = data.get("_proxy_metadata", {})
                            metadata["email"] = email
                            metadata["last_check_timestamp"] = time.time()
                            data["_proxy_metadata"] = metadata
                            f.seek(0)
                            json.dump(data, f, indent=2)
                            f.truncate()
                    except Exception as e:
                        logging.error(f"Failed to update metadata for '{path}': {e}")

        logging.info("OAuth credential processing complete.")
        oauth_credentials = final_oauth_credentials

    # [NEW] Load provider-specific params
    litellm_provider_params = {
        "gemini_cli": {"project_id": os.getenv("GEMINI_CLI_PROJECT_ID")}
    }

    # The client now uses the root logger configuration
    client = RotatingClient(
        api_keys=api_keys,
        oauth_credentials=oauth_credentials,  # Pass OAuth config
        configure_logging=True,
        litellm_provider_params=litellm_provider_params,
        ignore_models=ignore_models,
        whitelist_models=whitelist_models,
        enable_request_logging=ENABLE_REQUEST_LOGGING,
        max_concurrent_requests_per_key=max_concurrent_requests_per_key,
    )

    client.background_refresher.start()  # Start the background task
    app.state.rotating_client = client
    app.state._start_time = time.time()

    # Warn if no provider credentials are configured
    if not client.all_credentials:
        logging.warning("=" * 70)
        logging.warning("⚠️  NO PROVIDER CREDENTIALS CONFIGURED")
        logging.warning("The proxy is running but cannot serve any LLM requests.")
        logging.warning(
            "Launch the credential tool to add API keys or OAuth credentials."
        )
        logging.warning("  • Executable: Run with --add-credential flag")
        logging.warning("  • Source: python src/proxy_app/main.py --add-credential")
        logging.warning("=" * 70)

    os.environ["LITELLM_LOG"] = "ERROR"
    try:
        litellm.set_verbose = False
    except AttributeError:
        pass
    litellm.drop_params = True
    if USE_EMBEDDING_BATCHER:
        batcher = EmbeddingBatcher(client=client)
        app.state.embedding_batcher = batcher
        logging.info("RotatingClient and EmbeddingBatcher initialized.")
    else:
        app.state.embedding_batcher = None
        logging.info("RotatingClient initialized (EmbeddingBatcher disabled).")

    # Start model info service in background (fetches pricing/capabilities data)
    # This runs asynchronously and doesn't block proxy startup
    model_info_service = await init_model_info_service()
    app.state.model_info_service = model_info_service
    logging.info("Model info service started (fetching pricing data in background).")

    # [NEW] Initialize Router
    initialize_router(client)
    logging.info("Router system initialized and linked with RotatingClient.")

    # [NEW] Start Health Checker
    router_wrapper = get_router()
    # Access the integration layer to get adapters
    health_checker = HealthChecker(router_wrapper.router_integration)
    await health_checker.start()
    app.state.health_checker = health_checker

    # Initialize and start provider status tracker
    from proxy_app.status_api import initialize_status_tracker

    status_tracker = initialize_status_tracker(app)
    app.state.provider_status_tracker = status_tracker
    logging.info("Provider status tracker initialized and started")

    # Run models.dev auto-discovery in background (non-blocking)
    async def _run_models_dev_discovery():
        try:
            from rotator_library.models_dev_discovery import run_discovery

            discoveries, changes = await run_discovery(
                update_config=False, save_cache=True
            )
            total_new = sum(len(d["new_models"]) for d in discoveries)
            if total_new > 0:
                logging.info(
                    f"models.dev discovery: found {total_new} new free models "
                    f"across {len(discoveries)} providers. "
                    f"Run 'python scripts/discover_free_models.py' for details."
                )
        except Exception as e:
            logging.warning(f"models.dev discovery failed (non-critical): {e}")

    asyncio.create_task(_run_models_dev_discovery())

    yield

    # Stop provider status tracker
    if (
        hasattr(app.state, "provider_status_tracker")
        and app.state.provider_status_tracker
    ):
        await app.state.provider_status_tracker.stop()
        logging.info("Provider status tracker stopped")

    await client.background_refresher.stop()  # Stop the background task on shutdown
    if app.state.embedding_batcher:
        await app.state.embedding_batcher.stop()
    await client.close()

    # Stop model info service
    if hasattr(app.state, "model_info_service") and app.state.model_info_service:
        await app.state.model_info_service.stop()

    if app.state.embedding_batcher:
        logging.info("RotatingClient and EmbeddingBatcher closed.")
    else:
        logging.info("RotatingClient closed.")


# --- FastAPI App Setup ---
app = FastAPI(lifespan=lifespan)


def _normalize_responses_content(content: Any) -> str:
    """Flatten Responses-API content into plain text.

    The Responses API uses "input_text" for user/developer turns and
    "output_text" for assistant turns; the plain "text" type is the
    chat-completions spelling. Accept all three, otherwise a Codex turn
    arrives as an empty message and the provider rejects it.
    """
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict):
                part_type = part.get("type")
                if part_type in ("text", "input_text", "output_text"):
                    if isinstance(part.get("text"), str):
                        text_parts.append(part["text"])
                elif isinstance(part.get("content"), str):
                    text_parts.append(part["content"])
            elif isinstance(part, str):
                text_parts.append(part)

        if text_parts:
            return "\n".join(text_parts)
        return ""

    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        if isinstance(content.get("content"), str):
            return content["content"]

    return ""


_FORWARDED_STATUS_DETAILS = {
    400: "the provider rejected the request",
    401: "the provider rejected the credentials",
    402: "the provider requires payment for this request",
    403: "the provider refused access to this model",
    404: "the provider does not carry this model",
    429: "the provider rate limited this request",
}


# A 500 raised by this process (not by the provider) has no upstream status to
# forward, and str(exc) there is a bug's traceback: never useful to a caller.
_GATEWAY_ERROR_DETAIL = "an unexpected error occurred inside the gateway"


def _forwarded_detail(status: int) -> str:
    """Return the fixed detail that accompanies a forwarded status.

    The provider's own message is deliberately NOT forwarded. It can carry a
    traceback, an internal file path, or an upstream URL holding a key, and
    copying it into an HTTP response exposes it to whoever called the gateway
    (CodeQL ``py/stack-trace-exposure``). A constant phrase per status tells
    the caller what happened without echoing provider internals; the raw
    exception stays in this process for logs.
    """
    return _FORWARDED_STATUS_DETAILS.get(status, "the provider rejected the request")


def _upstream_error_status(exc: BaseException) -> tuple[int | None, str]:
    """Map a provider exception onto the HTTP status the client should see.

    Returns ``(status, detail)``; ``status`` is None when the exception does
    not carry a usable upstream status, and the caller then keeps its own
    default handling.

    A provider that simply does not carry the requested model answers 404.
    That status must survive the hop through the gateway: as a 500 it reads
    as a transient fault, so clients retry a permanent error and finally
    report it as something unrelated ("high demand", "connection reset").
    Forwarding 404 lets the client show the real cause, and stops the retries.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError):
        status = None

    if status in (400, 401, 402, 403, 404, 429):
        return status, _forwarded_detail(status)
    return None, ""


def _responses_tools_to_chat(tools: Any) -> list:
    """Translate Responses-API tool definitions into chat-completions tools.

    The Responses API flattens a function tool::

        {"type": "function", "name": "f", "description": ..., "parameters": ...}

    while chat completions nests it under a ``function`` key. Sending the
    Responses shape upstream means the provider sees no usable tools at all,
    which is why a model asked to call a tool answered "tool choice is none".
    """
    if not isinstance(tools, list):
        return []
    out: list = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and "function" in tool:
            # Already in chat-completions shape.
            out.append(tool)
            continue
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            # Built-in Responses tools (web_search, file_search, ...) have no
            # chat-completions equivalent; dropping them is better than
            # sending a tool the provider will reject.
            continue
        function: Dict[str, Any] = {"name": name}
        if isinstance(tool.get("description"), str):
            function["description"] = tool["description"]
        params = tool.get("parameters")
        function["parameters"] = params if isinstance(params, dict) else {"type": "object", "properties": {}}
        out.append({"type": "function", "function": function})
    return out


def _responses_tool_choice_to_chat(choice: Any) -> Any:
    """Translate Responses ``tool_choice`` into the chat-completions form."""
    if choice is None:
        return None
    if isinstance(choice, str):
        return choice
    if isinstance(choice, dict):
        name = choice.get("name")
        if isinstance(name, str) and name:
            return {"type": "function", "function": {"name": name}}
    return None


def _responses_input_to_messages(body: Dict[str, Any]) -> list:
    """Translate a Responses-API ``input`` payload into chat messages.

    Besides plain turns, Codex replays the tool loop as ``function_call`` and
    ``function_call_output`` items. Those must become an assistant message with
    ``tool_calls`` and a ``tool`` role message; passing the raw items through as
    chat messages produces a transcript the provider rejects.
    """
    messages: list = []
    pending_calls: list = []

    def _flush_calls() -> None:
        if pending_calls:
            messages.append({"role": "assistant", "content": None, "tool_calls": list(pending_calls)})
            pending_calls.clear()

    raw_input = body.get("input")
    if isinstance(raw_input, str):
        return [{"role": "user", "content": raw_input}]
    if not isinstance(raw_input, list):
        return messages

    for item in raw_input:
        if not isinstance(item, dict):
            _flush_calls()
            messages.append({"role": "user", "content": str(item)})
            continue
        item_type = item.get("type")
        if item_type == "function_call":
            call_id = item.get("call_id") or item.get("id") or f"call_{len(pending_calls)}"
            arguments = item.get("arguments")
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments or {})
            pending_calls.append(
                {
                    "id": str(call_id),
                    "type": "function",
                    "function": {"name": item.get("name") or "", "arguments": arguments},
                }
            )
            continue
        if item_type == "function_call_output":
            _flush_calls()
            output = item.get("output")
            if not isinstance(output, str):
                output = json.dumps(output) if output is not None else ""
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(item.get("call_id") or ""),
                    "content": output,
                }
            )
            continue
        if item_type == "reasoning":
            # Encrypted reasoning items carry no chat-completions equivalent.
            continue
        _flush_calls()
        if item_type == "message" or "role" in item:
            messages.append(
                {
                    "role": item.get("role", "user"),
                    "content": _normalize_responses_content(item.get("content", "")),
                }
            )
        else:
            messages.append(item)
    _flush_calls()
    return messages


def _to_responses_usage(usage: Any) -> Dict[str, Any] | None:
    """Normalize provider usage into the Responses API's token field names.

    Chat completions report ``prompt_tokens``/``completion_tokens``; the
    Responses API reads ``input_tokens``/``output_tokens``. Passing the chat
    shape through makes clients report zero tokens used.
    """
    if not isinstance(usage, dict):
        return None
    if "input_tokens" in usage or "output_tokens" in usage:
        return usage
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if prompt is None and completion is None:
        return None
    total = usage.get("total_tokens")
    if total is None:
        total = (prompt or 0) + (completion or 0)
    normalized: Dict[str, Any] = {
        "input_tokens": prompt or 0,
        "output_tokens": completion or 0,
        "total_tokens": total,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    }
    cached = usage.get("prompt_tokens_details")
    if isinstance(cached, dict) and isinstance(cached.get("cached_tokens"), int):
        normalized["input_tokens_details"]["cached_tokens"] = cached["cached_tokens"]
    return normalized


async def _responses_sse(chunks, model: str):
    """Translate a chat-completions stream into Responses-API SSE events.

    The Responses API does not speak chat-completions SSE. A client such as
    Codex expects the event sequence ``response.created`` -> ``*.delta`` ->
    ``response.completed`` and ignores anything else, so a chat-shaped stream
    leaves it waiting for a completion event that never arrives.

    The upstream stream is consumed here, so the text is accumulated and the
    final event carries the whole message plus the usage the provider
    reported.
    """
    import time as _time

    response_id = f"resp_{uuid.uuid4().hex[:24]}"
    item_id = f"msg_{uuid.uuid4().hex[:24]}"
    created = int(_time.time())
    sequence = 0
    text_parts: list[str] = []
    usage = None
    finish_reason = None
    tool_calls: dict[int, dict] = {}
    next_output_index = 1  # 0 is the assistant message item

    def _event(name: str, payload: dict) -> bytes:
        return f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")

    def _shell(status: str) -> dict:
        return {
            "id": response_id,
            "object": "response",
            "created": created,
            "model": model,
            "status": status,
            "output": [],
            "usage": usage,
        }

    def _message(status: str) -> dict:
        return {
            "id": item_id,
            "type": "message",
            "status": status,
            "role": "assistant",
            "content": [{"type": "output_text", "text": "".join(text_parts), "annotations": []}],
        }

    def _base(event_type: str, extra: dict | None = None) -> dict:
        nonlocal sequence
        payload = {"type": event_type, "sequence_number": sequence}
        sequence += 1
        if extra:
            payload.update(extra)
        return payload

    yield _event(
        "response.created",
        _base("response.created", {"response": _shell("in_progress")}),
    )
    yield _event(
        "response.output_item.added",
        _base(
            "response.output_item.added",
            {
                "output_index": 0,
                "item": {
                    "id": item_id,
                    "type": "message",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                },
            },
        ),
    )
    yield _event(
        "response.content_part.added",
        _base(
            "response.content_part.added",
            {
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
        ),
    )

    try:
        async for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            choices = chunk.get("choices") or []
            if not choices:
                # Providers report usage on a final chunk with no choices.
                chunk_usage = chunk.get("usage")
                if chunk_usage:
                    usage = chunk_usage
                continue
            choice = choices[0] or {}
            delta = choice.get("delta") or {}
            piece = delta.get("content")
            if isinstance(piece, str) and piece:
                text_parts.append(piece)
                yield _event(
                    "response.output_text.delta",
                    _base(
                        "response.output_text.delta",
                        {
                            "item_id": item_id,
                            "output_index": 0,
                            "content_index": 0,
                            "delta": piece,
                        },
                    ),
                )

            # Streamed tool calls arrive as delta.tool_calls fragments that must
            # be reassembled per index and re-emitted as Responses-API
            # function_call items, which is what a harness actually executes.
            for fragment in delta.get("tool_calls") or []:
                if not isinstance(fragment, dict):
                    continue
                try:
                    index = int(fragment.get("index", 0))
                except (TypeError, ValueError):
                    index = 0
                slot = tool_calls.get(index)
                if slot is None:
                    slot = {
                        "item_id": f"fc_{uuid.uuid4().hex[:24]}",
                        "call_id": "",
                        "name": "",
                        "arguments": "",
                        "output_index": None,
                    }
                    tool_calls[index] = slot
                function = fragment.get("function") or {}
                if fragment.get("id") and not slot["call_id"]:
                    slot["call_id"] = str(fragment["id"])
                if isinstance(function.get("name"), str) and function["name"]:
                    slot["name"] = function["name"]
                args_piece = function.get("arguments")
                if not isinstance(args_piece, str):
                    args_piece = ""
                if slot["output_index"] is None:
                    # First sighting of this call: open the output item. Index 0
                    # belongs to the assistant message, so calls start at 1.
                    slot["output_index"] = next_output_index
                    next_output_index += 1
                    yield _event(
                        "response.output_item.added",
                        _base(
                            "response.output_item.added",
                            {
                                "output_index": slot["output_index"],
                                "item": {
                                    "id": slot["item_id"],
                                    "type": "function_call",
                                    "status": "in_progress",
                                    "call_id": slot["call_id"] or f"call_{uuid.uuid4().hex[:16]}",
                                    "name": slot["name"],
                                    "arguments": "",
                                },
                            },
                        ),
                    )
                if args_piece:
                    slot["arguments"] += args_piece
                    yield _event(
                        "response.function_call_arguments.delta",
                        _base(
                            "response.function_call_arguments.delta",
                            {
                                "item_id": slot["item_id"],
                                "output_index": slot["output_index"],
                                "delta": args_piece,
                            },
                        ),
                    )
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
            chunk_usage = chunk.get("usage")
            if chunk_usage:
                usage = chunk_usage
    except Exception as exc:  # upstream failed mid-stream
        _status, _detail = _upstream_error_status(exc)
        # A 5xx carries no forwardable status and the raw exception text is
        # never sent (py/stack-trace-exposure). Fall back to a fixed phrase so
        # the caller still learns that the stream failed.
        detail = _detail or "An unexpected error occurred during the stream"
        yield _event(
            "error",
            {
                "type": "error",
                "code": "upstream_error",
                "message": detail,
                "param": None,
            },
        )
        # The SSE headers are already out, so the HTTP status cannot change
        # any more. End the stream with the Responses API's own failure event
        # instead of raising: an exception here aborts the connection and the
        # client never sees the reason.
        failed = _shell("failed")
        failed["error"] = {"code": "upstream_error", "message": detail}
        yield _event(
            "response.failed",
            _base("response.failed", {"response": failed}),
        )
        return

    full_text = "".join(text_parts)
    yield _event(
        "response.output_text.done",
        _base(
            "response.output_text.done",
            {
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "text": full_text,
            },
        ),
    )
    yield _event(
        "response.content_part.done",
        _base(
            "response.content_part.done",
            {
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": full_text, "annotations": []},
            },
        ),
    )
    yield _event(
        "response.output_item.done",
        _base("response.output_item.done", {"output_index": 0, "item": _message("completed")}),
    )

    # Close out every function_call item, then list them in the final response.
    tool_items: list[dict] = []
    for index in sorted(tool_calls):
        slot = tool_calls[index]
        item = {
            "id": slot["item_id"],
            "type": "function_call",
            "status": "completed",
            "call_id": slot["call_id"] or f"call_{uuid.uuid4().hex[:16]}",
            "name": slot["name"],
            "arguments": slot["arguments"] or "{}",
        }
        yield _event(
            "response.function_call_arguments.done",
            _base(
                "response.function_call_arguments.done",
                {
                    "item_id": slot["item_id"],
                    "output_index": slot["output_index"],
                    "arguments": item["arguments"],
                },
            ),
        )
        yield _event(
            "response.output_item.done",
            _base(
                "response.output_item.done",
                {"output_index": slot["output_index"], "item": item},
            ),
        )
        tool_items.append(item)

    final = _shell("completed")
    final_output = []
    if full_text or not tool_items:
        final_output.append(_message("completed"))
    final_output.extend(tool_items)
    final["output"] = final_output
    if usage is None:
        usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }
    final["usage"] = _to_responses_usage(usage) or usage
    yield _event(
        "response.completed",
        _base("response.completed", {"response": final}),
    )


# Configure CORS - open for wide compatibility
allow_origins = ["*"]
allow_credentials = True

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)
api_key_header = APIKeyHeader(name="Authorization", auto_error=False)

# Import and mount status API router
print(" → Mounting provider status API routes...")
with _console.status("[dim]Mounting provider status API routes...", spinner="dots"):
    from proxy_app.status_api import router as status_router
    from proxy_app.cliproxyapi_api import router as cliproxyapi_router
    from proxy_app.model_api import router as model_router
    from proxy_app.outcomes_api import router as outcomes_router

# Mount status API routes
app.include_router(status_router)
app.include_router(cliproxyapi_router)
app.include_router(model_router)
app.include_router(outcomes_router)

# Initialize task telemetry tables (best-effort; buffer DB for the routing brain)
try:
    from proxy_app import task_telemetry

    task_telemetry.init_db()
except Exception:
    logging.exception("task telemetry init failed; continuing without it")


def get_rotating_client(request: Request) -> RotatingClient:
    """Dependency to get the rotating client instance from the app state."""
    return request.app.state.rotating_client


def get_embedding_batcher(request: Request) -> EmbeddingBatcher:
    """Dependency to get the embedding batcher instance from the app state."""
    return request.app.state.embedding_batcher


async def verify_api_key(auth: str = Depends(api_key_header)):
    """Dependency to verify the proxy API key."""
    # If PROXY_API_KEY is not set or empty, skip verification (open access)
    if not PROXY_API_KEY:
        return auth
    if not auth or auth != f"Bearer {PROXY_API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid or missing API Key")
    return auth


async def streaming_response_wrapper(
    request: Request,
    request_data: dict,
    response_stream: AsyncGenerator[str, None],
    logger: Optional[DetailedLogger] = None,
) -> AsyncGenerator[str, None]:
    """
    Wraps a streaming response to log the full response after completion
    and ensures any errors during the stream are sent to the client.
    """
    response_chunks = []
    full_response = {}

    try:
        async for chunk_str in response_stream:
            if await request.is_disconnected():
                logging.warning("Client disconnected, stopping stream.")
                break
            yield chunk_str
            if chunk_str.strip() and chunk_str.startswith("data:"):
                content = chunk_str[len("data:") :].strip()
                if content != "[DONE]":
                    try:
                        chunk_data = json.loads(content)
                        response_chunks.append(chunk_data)
                        if logger:
                            logger.log_stream_chunk(chunk_data)
                    except json.JSONDecodeError:
                        pass
    except Exception as e:
        logging.error(f"An error occurred during the response stream: {e}")
        # Yield a final error message to the client to ensure they are not left hanging.
        error_payload = {
            "error": {
                # Not str(e): a stream failure can carry a traceback, a local
                # path or an upstream URL with a key in it, and this frame goes
                # straight to the caller (py/stack-trace-exposure). The detail
                # is logged below instead.
                "message": "An unexpected error occurred during the stream",
                "type": "proxy_internal_error",
                "code": 500,
            }
        }
        yield f"data: {json.dumps(error_payload)}\n\n"
        yield "data: [DONE]\n\n"
        # Also log this as a failed request
        if logger:
            logger.log_final_response(
                status_code=500, headers=None, body={"error": str(e)}
            )
        return  # Stop further processing
    finally:
        if response_chunks:
            # --- Aggregation Logic ---
            final_message: Dict[str, Any] = {"role": "assistant"}
            aggregated_tool_calls = {}
            usage_data = None
            finish_reason = None

            for chunk in response_chunks:
                if "choices" in chunk and chunk["choices"]:
                    choice = chunk["choices"][0]
                    delta = choice.get("delta", {})

                    # Dynamically aggregate all fields from the delta
                    for key, value in delta.items():
                        if value is None:
                            continue

                        if key == "content":
                            if "content" not in final_message:
                                final_message["content"] = ""
                            if value:
                                final_message["content"] += value

                        elif key == "tool_calls":
                            for tc_chunk in value:
                                index = tc_chunk["index"]
                                if index not in aggregated_tool_calls:
                                    aggregated_tool_calls[index] = {
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    }
                                # Ensure 'function' key exists for this index before accessing its sub-keys
                                if "function" not in aggregated_tool_calls[index]:
                                    aggregated_tool_calls[index]["function"] = {
                                        "name": "",
                                        "arguments": "",
                                    }
                                if tc_chunk.get("id"):
                                    aggregated_tool_calls[index]["id"] = tc_chunk["id"]
                                if "function" in tc_chunk:
                                    if "name" in tc_chunk["function"]:
                                        if tc_chunk["function"]["name"] is not None:
                                            aggregated_tool_calls[index]["function"][
                                                "name"
                                            ] += tc_chunk["function"]["name"]
                                    if "arguments" in tc_chunk["function"]:
                                        if (
                                            tc_chunk["function"]["arguments"]
                                            is not None
                                        ):
                                            aggregated_tool_calls[index]["function"][
                                                "arguments"
                                            ] += tc_chunk["function"]["arguments"]

                        elif key == "function_call":
                            if "function_call" not in final_message:
                                final_message["function_call"] = {
                                    "name": "",
                                    "arguments": "",
                                }
                            if "name" in value:
                                if value["name"] is not None:
                                    final_message["function_call"]["name"] += value[
                                        "name"
                                    ]
                            if "arguments" in value:
                                if value["arguments"] is not None:
                                    final_message["function_call"]["arguments"] += (
                                        value["arguments"]
                                    )

                        else:  # Generic key handling for other data like 'reasoning'
                            # FIX: Role should always replace, never concatenate
                            if key == "role":
                                final_message[key] = value
                            elif key not in final_message:
                                final_message[key] = value
                            elif isinstance(final_message.get(key), str):
                                final_message[key] += value
                            else:
                                final_message[key] = value

                    if "finish_reason" in choice and choice["finish_reason"]:
                        finish_reason = choice["finish_reason"]

                if "usage" in chunk and chunk["usage"]:
                    usage_data = chunk["usage"]

            # --- Final Response Construction ---
            if aggregated_tool_calls:
                final_message["tool_calls"] = list(aggregated_tool_calls.values())
                # CRITICAL FIX: Override finish_reason when tool_calls exist
                # This ensures OpenCode and other agentic systems continue the conversation loop
                finish_reason = "tool_calls"

            # Ensure standard fields are present for consistent logging
            for field in ["content", "tool_calls", "function_call"]:
                if field not in final_message:
                    final_message[field] = None

            first_chunk = response_chunks[0]
            final_choice = {
                "index": 0,
                "message": final_message,
                "finish_reason": finish_reason,
            }

            full_response = {
                "id": first_chunk.get("id"),
                "object": "chat.completion",
                "created": first_chunk.get("created"),
                "model": first_chunk.get("model"),
                "choices": [final_choice],
                "usage": usage_data,
            }

        if logger:
            logger.log_final_response(
                status_code=200,
                headers=None,  # Headers are not available at this stage
                body=full_response,
            )


@app.post("/v1/responses")
async def responses_endpoint(
    request: Request,
    client: RotatingClient = Depends(get_rotating_client),
    _=Depends(verify_api_key),
):
    """
    OpenAI Responses API compatibility layer.
    Translates Requests API format to Chat Completions format.
    """

    def _to_plain_dict(response_obj: Any) -> Dict[str, Any]:
        if isinstance(response_obj, dict):
            return response_obj

        if isinstance(response_obj, JSONResponse):
            try:
                return json.loads(response_obj.body)
            except Exception:
                return {}

        if hasattr(response_obj, "model_dump"):
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning)
                    dumped = response_obj.model_dump(exclude_unset=True, exclude_none=True)
                if isinstance(dumped, dict):
                    return dumped
            except Exception:
                pass

        if hasattr(response_obj, "dict"):
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning)
                    dumped = response_obj.dict()
                if isinstance(dumped, dict):
                    return dumped
            except Exception:
                pass

        return {}

    try:
        body = await request.json()
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON")

    # 1. Translate Request
    messages = []
    if "instructions" in body:
        messages.append({"role": "system", "content": body["instructions"]})

    messages.extend(_responses_input_to_messages(body))

    chat_body = {
        "model": body.get("model"),
        "messages": messages,
        "stream": body.get("stream", False),
        "temperature": body.get("temperature"),
        "top_p": body.get("top_p"),
        "max_tokens": body.get("max_tokens") or body.get("max_output_tokens") or 4096,
    }

    # Tools are what make a harness useful: without them the provider sees no
    # tool definitions at all and a client that replays a tool loop breaks.
    tools = _responses_tools_to_chat(body.get("tools"))
    if tools:
        chat_body["tools"] = tools
        tool_choice = _responses_tool_choice_to_chat(body.get("tool_choice"))
        if tool_choice is not None:
            chat_body["tool_choice"] = tool_choice
        if isinstance(body.get("parallel_tool_calls"), bool):
            chat_body["parallel_tool_calls"] = body["parallel_tool_calls"]

    # Codex sends the reasoning ladder as {"effort": ...}.
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and isinstance(reasoning.get("effort"), str):
        chat_body["reasoning_effort"] = reasoning["effort"]

    # Ask for usage on the final stream chunk so response.completed reports real
    # token counts. litellm.drop_params is True, so providers that reject the
    # field have it stripped rather than failing the request.
    if chat_body.get("stream"):
        chat_body["stream_options"] = {"include_usage": True}

    # Filter None values
    chat_body = {k: v for k, v in chat_body.items() if v is not None}

    # 2. Call Router
    router = get_router()
    try:
        response = await router.handle_chat_completions(chat_body, request)
    except Exception as e:
        # A provider that does not carry the requested model answers 404.
        # Forward that status instead of letting it become a 500: a 500 looks
        # transient, so clients (Codex, OpenCode) retry a permanent error and
        # finally report it as something unrelated ("high demand").
        _status, _detail = _upstream_error_status(e)
        if _status is not None:
            raise HTTPException(status_code=_status, detail=_detail)
        raise

    # 3. Translate Response
    if chat_body.get("stream"):
        # Pull the first chunk before the response starts. A provider that
        # does not carry the model fails on that first read, so the error can
        # still be reported as a real HTTP status. Once the SSE headers are
        # out, the status is fixed and only a 200 with an error event is
        # possible, which the client then reports as a generic failure.
        stream_iter = response.__aiter__()
        try:
            first_chunk = await stream_iter.__anext__()
        except StopAsyncIteration:
            first_chunk = None
        except Exception as e:
            _status, _detail = _upstream_error_status(e)
            if _status is not None:
                raise HTTPException(status_code=_status, detail=_detail)
            raise

        async def _with_first():
            if first_chunk is not None:
                yield first_chunk
            async for chunk in stream_iter:
                yield chunk

        return StreamingResponse(
            _responses_sse(_with_first(), chat_body.get("model") or "unknown"),
            media_type="text/event-stream",
        )

    content_body = _to_plain_dict(response)

    if content_body and "choices" in content_body:
        output = []
        for choice in content_body.get("choices", []):
            message = choice.get("message", {}) if isinstance(choice, dict) else {}
            role = message.get("role", "assistant")
            text_content = message.get("content", "")
            if not isinstance(text_content, str):
                text_content = _normalize_responses_content(text_content)

            if text_content:
                output.append(
                    {
                        "id": f"msg_{uuid.uuid4().hex[:24]}",
                        "type": "message",
                        "status": "completed",
                        "role": role,
                        "content": [{"type": "output_text", "text": text_content, "annotations": []}],
                    }
                )

            # Chat completions returns tool calls on the message; the Responses
            # API expects them as separate function_call output items.
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") or {}
                arguments = function.get("arguments")
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments or {})
                output.append(
                    {
                        "id": f"fc_{uuid.uuid4().hex[:24]}",
                        "type": "function_call",
                        "status": "completed",
                        "call_id": call.get("id") or f"call_{uuid.uuid4().hex[:16]}",
                        "name": function.get("name") or "",
                        "arguments": arguments,
                    }
                )

        new_response = {
            "id": content_body.get("id"),
            "object": "response",
            "created": content_body.get("created"),
            "model": content_body.get("model"),
            "status": "completed",
            "output": output,
            "usage": _to_responses_usage(content_body.get("usage")),
        }
        return JSONResponse(content=new_response)

    return response


@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    client: RotatingClient = Depends(get_rotating_client),
    _=Depends(verify_api_key),
):
    """
    OpenAI-compatible endpoint powered by the RouterWrapper.
    Handles virtual models, fallbacks, and standard requests.
    """
    # Parse request body once
    try:
        request_data = await request.json()
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON in request body.")

    # Use RouterWrapper to handle the request
    try:
        # Task-class telemetry (routing brain Phase 3): opt-in via headers.
        task_class = (request.headers.get("x-task-class") or "").strip() or None
        task_id = (request.headers.get("x-task-id") or "").strip() or None
        virtual_model = str(request_data.get("model") or "")

        def _record_task_request(status: str, error: str | None = None, result_obj=None) -> None:
            if not (task_class or task_id):
                return
            concrete_model = None
            concrete_provider = None
            if isinstance(result_obj, dict):
                concrete_model = result_obj.get("model")
                concrete_provider = result_obj.get("provider")
            from proxy_app import task_telemetry

            task_telemetry.record_gateway_request(
                request_id=None,
                virtual_model=virtual_model,
                task_class=task_class,
                task_id=task_id,
                concrete_provider=concrete_provider if isinstance(concrete_provider, str) else None,
                concrete_model=concrete_model if isinstance(concrete_model, str) else None,
                stream=bool(request_data.get("stream", False)),
                status=status,
                error=error,
            )

        router = get_router()
        result = await router.handle_chat_completions(request_data, request)
        # If streaming, wrap in StreamingResponse with proper SSE format
        if request_data.get("stream", False):
            request_id = f"req_{uuid.uuid4().hex[:16]}"
            _record_task_request("stream_started")
            async def _sse_wrap(gen):
                try:
                    async for chunk in gen:
                        if isinstance(chunk, dict):
                            yield f"data: {json.dumps(chunk)}\n\n"
                        else:
                            yield f"data: {chunk}\n\n"
                    yield "data: [DONE]\n\n"
                    _record_task_request("success")
                except Exception as e:
                    _record_task_request("error", str(e))
                    # str(e) can contain quotes/newlines from LiteLLM/provider errors.
                    # Streaming headers are already sent here, so emit an
                    # OpenAI-compatible chunk instead of a bare {"error": ...}
                    # object. AI SDK/OpenCode validates every SSE item as a
                    # chat.completion.chunk and rejects non-OpenAI error shapes.
                    # The chunk text is user-visible, so it must not carry the
                    # upstream error body (may contain URLs/credentials). Log
                    # the full message and give the request id instead.
                    logging.error(
                        "[%s] Gateway stream error: %s", request_id, str(e)[:2000]
                    )
                    error_text = safe_error_detail(
                        e, request_id=request_id, prefix="Gateway stream error"
                    )
                    error_chunk = {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": request_data.get("model", "unknown"),
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": error_text},
                                "finish_reason": None,
                            }
                        ],
                    }
                    # #371: this used to end with finish_reason "stop" and
                    # data: [DONE], which is byte-identical to a successful
                    # answer, so every client scored a dead stream as a
                    # completed call. Terminal failure now ends with an
                    # explicit "error" finish reason and no success sentinel;
                    # the OpenAI SDKs end iteration at EOF and treat a chunk
                    # with an error finish_reason as a failed completion.
                    final_chunk = {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": request_data.get("model", "unknown"),
                        "error": {
                            "message": error_text,
                            "type": "gateway_stream_error",
                            "code": "stream_failed",
                            "request_id": request_id,
                        },
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": "error",
                            }
                        ],
                    }
                    yield f"data: {json.dumps(error_chunk)}\n\n"
                    yield f"data: {json.dumps(final_chunk)}\n\n"
            return StreamingResponse(_sse_wrap(result), media_type="text/event-stream")
        _record_task_request("success", result_obj=result if isinstance(result, dict) else None)
        # ponytail: serialize litellm ModelResponse to dict before FastAPI return.
        # OpenAI SDK Message/Choices expect 10 fields but litellm returns 5 populated;
        # Pydantic UserWarning on serialize -> malformed JSON -> opencode UnknownError.
        # Stream path already dumps to dict in _sse_wrap.
        import warnings
        if isinstance(result, dict):
            return JSONResponse(content=result)
        if isinstance(result, JSONResponse):
            return result
        if hasattr(result, "model_dump"):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                dumped = result.model_dump(exclude_unset=True, exclude_none=True)
            return JSONResponse(content=dumped)
        if hasattr(result, "dict"):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                dumped = result.dict()
            return JSONResponse(content=dumped)
        logging.warning(f"chat_completions: unserializable result type {type(result)}")
        return result
    except Exception as e:
        logging.error(f"Router delegation failed: {e}.")
        try:
            _record_task_request("error", str(e))
        except Exception:
            pass
        if isinstance(e, HTTPException):
            raise e
        # Keep a provider's own status when it is meaningful (404 model not
        # found, 401/403 auth, 429 rate limit). Detail stays sanitised (#446).
        _status, _detail = _upstream_error_status(e)
        if _status is not None:
            raise HTTPException(status_code=_status, detail=_detail)
        raise HTTPException(status_code=500, detail=safe_error_detail(e))


@app.post("/v1/embeddings")
async def embeddings(
    request: Request,
    body: EmbeddingRequest,
    client: RotatingClient = Depends(get_rotating_client),
    batcher: Optional[EmbeddingBatcher] = Depends(get_embedding_batcher),
    _=Depends(verify_api_key),
):
    """
    OpenAI-compatible endpoint for creating embeddings.
    Supports two modes based on the USE_EMBEDDING_BATCHER flag:
    - True: Uses a server-side batcher for high throughput.
    - False: Passes requests directly to the provider.
    """
    try:
        request_data = body.model_dump(exclude_none=True)
        log_request_to_console(
            url=str(request.url),
            headers=dict(request.headers),
            client_info=(request.client.host, request.client.port),
            request_data=request_data,
        )
        if USE_EMBEDDING_BATCHER and batcher:
            # --- Server-Side Batching Logic ---
            request_data = body.model_dump(exclude_none=True)
            inputs = request_data.get("input", [])
            if isinstance(inputs, str):
                inputs = [inputs]

            tasks = []
            for single_input in inputs:
                individual_request = request_data.copy()
                individual_request["input"] = single_input
                tasks.append(batcher.add_request(individual_request))

            results = await asyncio.gather(*tasks)

            all_data = []
            total_prompt_tokens = 0
            total_tokens = 0
            for i, result in enumerate(results):
                result["data"][0]["index"] = i
                all_data.extend(result["data"])
                total_prompt_tokens += result["usage"]["prompt_tokens"]
                total_tokens += result["usage"]["total_tokens"]

            final_response_data = {
                "object": "list",
                "model": results[0]["model"],
                "data": all_data,
                "usage": {
                    "prompt_tokens": total_prompt_tokens,
                    "total_tokens": total_tokens,
                },
            }
            response = litellm.EmbeddingResponse(**final_response_data)

        else:
            # --- Direct Pass-Through Logic ---
            request_data = body.model_dump(exclude_none=True)
            if isinstance(request_data.get("input"), str):
                request_data["input"] = [request_data["input"]]

            response = await client.aembedding(request=request, **request_data)

        return response

    except HTTPException as e:
        # Re-raise HTTPException to ensure it's not caught by the generic Exception handler
        raise e
    except (
        litellm.InvalidRequestError,
        ValueError,
        litellm.ContextWindowExceededError,
    ) as e:
        raise HTTPException(status_code=400, detail=f"Invalid Request: {str(e)}")
    except litellm.AuthenticationError as e:
        raise HTTPException(status_code=401, detail=f"Authentication Error: {str(e)}")
    except litellm.RateLimitError as e:
        raise HTTPException(status_code=429, detail=f"Rate Limit Exceeded: {str(e)}")
    except (litellm.ServiceUnavailableError, litellm.APIConnectionError) as e:
        raise HTTPException(status_code=503, detail=f"Service Unavailable: {str(e)}")
    except litellm.Timeout as e:
        raise HTTPException(status_code=504, detail=f"Gateway Timeout: {str(e)}")
    except (litellm.InternalServerError, litellm.OpenAIError) as e:
        raise HTTPException(status_code=502, detail=f"Bad Gateway: {str(e)}")
    except Exception as e:
        logging.error(f"Embedding request failed: {e}")
        raise HTTPException(status_code=500, detail=_GATEWAY_ERROR_DETAIL)


@app.get("/")
def read_root():
    return {"Status": "API Key Proxy is running"}


@app.get("/health")
async def health_check(request: Request):
    client = request.app.state.rotating_client
    providers_up = bool(client.all_credentials)
    health = {
        "status": "healthy" if providers_up else "degraded",
        "providers_configured": providers_up,
        "uptime_seconds": int(time.time() - request.app.state._start_time)
        if hasattr(request.app.state, "_start_time")
        else None,
    }
    # Distributed gate observability (#233): expose counts so external
    # dashboards / health probes can see shared state at a glance.
    try:
        sc = getattr(client, "shared_cooldown", None)
        cg = getattr(client, "concurrency_gate", None)
        if sc is not None and cg is not None:
            # #782: cg.active_per_pair was renamed to a snapshot() API;
            # the stale attribute reference broke /health observability.
            snap = cg.snapshot()
            health["distributed_gate"] = {
                "shared_cooldown_db": getattr(sc, "db_path", None),
                "machine_id": getattr(sc, "machine_id", None),
                "active_cooldowns": len(snap["active_pairs"]),
                "active_concurrent_requests": snap["total_in_flight"],
                "source_machines": list(
                    {row["source_machine"] for row in sc.recent_cooldowns()[:50]}
                ),
            }
    except Exception as exc:  # pragma: no cover - observability only
        health["distributed_gate_error"] = str(exc)
    return health


@app.get("/v1/models")
async def list_models(
    request: Request,
    client: RotatingClient = Depends(get_rotating_client),
    _=Depends(verify_api_key),
    enriched: bool = True,
):
    """
    Returns a list of available models in the OpenAI-compatible format.

    Query Parameters:
        enriched: If True (default), returns detailed model info with pricing and capabilities.
                  If False, returns minimal OpenAI-compatible response.
    """
    model_ids = await client.get_all_available_models(grouped=False)

    # Get virtual models from router
    virtual_models = []
    try:
        router = get_router()
        if router and hasattr(router, "router_integration"):
            router_core = router.router_integration.router
            if router_core and hasattr(router_core, "virtual_models"):
                logging.debug(f"Found {len(router_core.virtual_models)} virtual models")
                for vm_name, vm_config in router_core.virtual_models.items():
                    virtual_models.append(
                        {
                            "id": vm_name,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "router",
                            "description": vm_config.get("description", ""),
                            "routing_type": "virtual",
                        }
                    )
    except Exception as e:
        logging.error(f"Could not load virtual models: {e}")

    if enriched and hasattr(request.app.state, "model_info_service"):
        model_info_service = request.app.state.model_info_service
        if model_info_service.is_ready:
            # Return enriched model data
            enriched_data = model_info_service.enrich_model_list(model_ids)
            # Add virtual models
            enriched_data.extend(virtual_models)
            return {"object": "list", "data": enriched_data}

    # Fallback to basic model cards
    model_cards = [
        {
            "id": model_id,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "Mirro-Proxy",
        }
        for model_id in model_ids
    ]
    # Add virtual models
    model_cards.extend(virtual_models)
    return {"object": "list", "data": model_cards}


@app.get("/v1/models/{model_id:path}")
async def get_model(
    model_id: str,
    request: Request,
    _=Depends(verify_api_key),
):
    """
    Returns detailed information about a specific model.

    Path Parameters:
        model_id: The model ID (e.g., "anthropic/claude-3-opus", "openrouter/openai/gpt-4")
    """
    if hasattr(request.app.state, "model_info_service"):
        model_info_service = request.app.state.model_info_service
        if model_info_service.is_ready:
            info = model_info_service.get_model_info(model_id)
            if info:
                return info.to_dict()

    # Return basic info if service not ready or model not found
    return {
        "id": model_id,
        "object": "model",
        "created": int(time.time()),
        "owned_by": model_id.split("/")[0] if "/" in model_id else "unknown",
    }


@app.get("/v1/model-info/stats")
async def model_info_stats(
    request: Request,
    _=Depends(verify_api_key),
):
    """
    Returns statistics about the model info service (for monitoring/debugging).
    """
    if hasattr(request.app.state, "model_info_service"):
        return request.app.state.model_info_service.get_stats()
    return {"error": "Model info service not initialized"}


@app.get("/v1/providers")
async def list_providers(_=Depends(verify_api_key)):
    """
    Returns a list of all available providers.
    """
    return list(PROVIDER_PLUGINS.keys())


@app.get("/v1/tps-stats")
async def tps_stats(
    _=Depends(verify_api_key),
    days: int = 7,
    min_samples: int = 5,
    export: bool = False,
):
    """
    Returns aggregated TPS (tokens-per-second) statistics per provider/model pair.

    Query Parameters:
        days: Number of days to look back (default: 7).
        min_samples: Minimum sample count to include a provider/model pair (default: 5).
        export: If True, also writes the results to config/self_tracked_tps.json (default: False).

    Returns:
        A JSON list of objects with median_tps, avg_tps, p95_tps, avg_ttft_ms, sample_count, etc.
    """
    try:
        from rotator_library.tps_export import aggregate_tps_stats, export_tps_stats

        if export:
            stats = export_tps_stats(days=days, min_samples=min_samples)
        else:
            stats = aggregate_tps_stats(days=days, min_samples=min_samples)

        return {"object": "list", "data": stats, "count": len(stats)}
    except Exception as e:
        logging.error(f"TPS stats request failed: {e}")
        raise HTTPException(status_code=500, detail=_GATEWAY_ERROR_DETAIL)


@app.post("/v1/token-count")
async def token_count(
    request: Request,
    client: RotatingClient = Depends(get_rotating_client),
    _=Depends(verify_api_key),
):
    """
    Calculates the token count for a given list of messages and a model.
    """
    try:
        data = await request.json()
        model = data.get("model")
        messages = data.get("messages")

        if not model or not messages:
            raise HTTPException(
                status_code=400, detail="'model' and 'messages' are required."
            )

        count = client.token_count(**data)
        return {"token_count": count}

    except Exception as e:
        logging.error(f"Token count failed: {e}")
        raise HTTPException(status_code=500, detail=_GATEWAY_ERROR_DETAIL)


@app.post("/v1/cost-estimate")
async def cost_estimate(request: Request, _=Depends(verify_api_key)):
    """
    Estimates the cost for a request based on token counts and model pricing.

    Request body:
        {
            "model": "anthropic/claude-3-opus",
            "prompt_tokens": 1000,
            "completion_tokens": 500,
            "cache_read_tokens": 0,       # optional
            "cache_creation_tokens": 0    # optional
        }

    Returns:
        {
            "model": "anthropic/claude-3-opus",
            "cost": 0.0375,
            "currency": "USD",
            "pricing": {
                "input_cost_per_token": 0.000015,
                "output_cost_per_token": 0.000075
            },
            "source": "model_info_service"  # or "litellm_fallback"
        }
    """
    try:
        data = await request.json()
        model = data.get("model")
        prompt_tokens = data.get("prompt_tokens", 0)
        completion_tokens = data.get("completion_tokens", 0)
        cache_read_tokens = data.get("cache_read_tokens", 0)
        cache_creation_tokens = data.get("cache_creation_tokens", 0)

        if not model:
            raise HTTPException(status_code=400, detail="'model' is required.")

        result = {
            "model": model,
            "cost": None,
            "currency": "USD",
            "pricing": {},
            "source": None,
        }

        # Try model info service first
        if hasattr(request.app.state, "model_info_service"):
            model_info_service = request.app.state.model_info_service
            if model_info_service.is_ready:
                cost = model_info_service.calculate_cost(
                    model,
                    prompt_tokens,
                    completion_tokens,
                    cache_read_tokens,
                    cache_creation_tokens,
                )
                if cost is not None:
                    cost_info = model_info_service.get_cost_info(model)
                    result["cost"] = cost
                    result["pricing"] = cost_info or {}
                    result["source"] = "model_info_service"
                    return result

        # Fallback to litellm
        try:
            import litellm

            # Create a mock response for cost calculation
            model_info = litellm.get_model_info(model)
            input_cost = model_info.get("input_cost_per_token", 0)
            output_cost = model_info.get("output_cost_per_token", 0)

            if input_cost or output_cost:
                cost = (prompt_tokens * input_cost) + (completion_tokens * output_cost)
                result["cost"] = cost
                result["pricing"] = {
                    "input_cost_per_token": input_cost,
                    "output_cost_per_token": output_cost,
                }
                result["source"] = "litellm_fallback"
                return result
        except Exception:
            pass

        result["source"] = "unknown"
        result["error"] = "Pricing data not available for this model"
        return result

    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Cost estimate failed: {e}")
        raise HTTPException(status_code=500, detail=_GATEWAY_ERROR_DETAIL)


if __name__ == "__main__":
    # Define ENV_FILE for onboarding checks using centralized path
    ENV_FILE = get_data_file(".env")

    # Check if launcher TUI should be shown (no arguments provided)
    if len(sys.argv) == 1:
        # No arguments - show launcher TUI (lazy import)
        from proxy_app.launcher_tui import run_launcher_tui

        run_launcher_tui()
        # Launcher modifies sys.argv and returns, or exits if user chose Exit
        # If we get here, user chose "Run Proxy" and sys.argv is modified
        # Re-parse arguments with modified sys.argv
        args = parser.parse_args()

    def needs_onboarding() -> bool:
        """
        Check if the proxy needs onboarding (first-time setup).
        Returns True if onboarding is needed, False otherwise.
        """
        # Only check if .env file exists
        # PROXY_API_KEY is optional (will show warning if not set)
        if not ENV_FILE.is_file():
            return True

        return False

    def show_onboarding_message():
        """Display clear explanatory message for why onboarding is needed."""
        os.system(
            "cls" if os.name == "nt" else "clear"
        )  # Clear terminal for clean presentation
        console.print(
            Panel.fit(
                "[bold cyan]🚀 LLM API Key Proxy - First Time Setup[/bold cyan]",
                border_style="cyan",
            )
        )
        console.print("[bold yellow]⚠️  Configuration Required[/bold yellow]\n")

        console.print("The proxy needs initial configuration:")
        console.print("  [red]❌ No .env file found[/red]")

        console.print("\n[bold]Why this matters:[/bold]")
        console.print("  • The .env file stores your credentials and settings")
        console.print("  • PROXY_API_KEY protects your proxy from unauthorized access")
        console.print("  • Provider API keys enable LLM access")

        console.print("\n[bold]What happens next:[/bold]")
        console.print("  1. We'll create a .env file with PROXY_API_KEY")
        console.print("  2. You can add LLM provider credentials (API keys or OAuth)")
        console.print("  3. The proxy will then start normally")

        console.print(
            "\n[bold yellow]⚠️  Note:[/bold yellow] The credential tool adds PROXY_API_KEY by default."
        )
        console.print("   You can remove it later if you want an unsecured proxy.\n")

        console.input(
            "[bold green]Press Enter to launch the credential setup tool...[/bold green]"
        )

    # Check if user explicitly wants to add credentials
    if args.add_credential:
        # Import and call ensure_env_defaults to create .env and PROXY_API_KEY if needed
        from rotator_library.credential_tool import (
            ensure_env_defaults,
            run_credential_tool,
        )

        ensure_env_defaults()
        # Reload environment variables after ensure_env_defaults creates/updates .env
        load_dotenv(ENV_FILE, override=True)
        run_credential_tool()
    else:
        # Check if onboarding is needed
        if needs_onboarding():
            # Import console from rich for better messaging
            from rich.console import Console
            from rich.panel import Panel

            console = Console()

            # Show clear explanatory message
            show_onboarding_message()

            # Launch credential tool automatically
            from rotator_library.credential_tool import (
                ensure_env_defaults,
                run_credential_tool,
            )

            ensure_env_defaults()
            load_dotenv(ENV_FILE, override=True)
            run_credential_tool()

            # After credential tool exits, reload and re-check
            load_dotenv(ENV_FILE, override=True)
            # Re-read PROXY_API_KEY from environment
            PROXY_API_KEY = os.getenv("PROXY_API_KEY")

            # Verify onboarding is complete
            if needs_onboarding():
                console.print("\n[bold red]❌ Configuration incomplete.[/bold red]")
                console.print(
                    "The proxy still cannot start. Please ensure PROXY_API_KEY is set in .env\n"
                )
                sys.exit(1)
            else:
                console.print("\n[bold green]✅ Configuration complete![/bold green]")
                console.print("\nStarting proxy server...\n")

        import uvicorn
        import socket, time
        # ponytail: reorder-chains restart can race Restart=always, leaving the
        # old listener bound briefly -> [Errno 98]. Wait up to 15s for the port
        # to free before bind. Raise the ceiling if reorder cadence tightens.
        def _wait_port_free(host, port, timeout=15.0):
            h = "127.0.0.1" if host in ("0.0.0.0", "::") else host
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                probe.settimeout(0.5)
                try:
                    if probe.connect_ex((h, port)) != 0:
                        return True
                finally:
                    probe.close()
                time.sleep(0.5)
            return False
        if args.fd is not None:
            # #901 socket handoff: llm-gateway.socket (systemd) owns the listening
            # socket, so restarts are zero-downtime -- the kernel queues connections
            # in the backlog while this process boots. Refuse to bind a garbage fd
            # when systemd did not actually pass sockets (LISTEN_FDS unset).
            if not os.environ.get("LISTEN_FDS"):
                logging.error(
                    "--fd %d given but LISTEN_FDS is unset; refusing to bind a "
                    "non-socket fd. Start via llm-gateway.socket (systemd).",
                    args.fd,
                )
                sys.exit(1)
            uvicorn.run(app, fd=args.fd)
        else:
            _wait_port_free(args.host, args.port)
            uvicorn.run(app, host=args.host, port=args.port)

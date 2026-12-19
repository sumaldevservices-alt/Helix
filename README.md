<p align="center">
  <img src="assets/readme-banner.svg" alt="Helix: a tool-using AI agent for your terminal workspace" width="100%" />
</p>

<p align="center">
  <a href="#quick-install">Install</a> ·
  <a href="#providers">Providers</a> ·
  <a href="#what-helix-can-do">Capabilities</a> ·
  <a href="#recurring-jobs">Scheduled jobs</a>
</p>

## Quick install

One command installs Helix for your user and starts the setup wizard. You only need Python 3.10+ (and `curl`); there is no `git clone`, no `cd`, and no `pip install` step. Helix has no third-party runtime dependencies.

### macOS, Linux, or WSL2

```bash
curl -fsSL https://raw.githubusercontent.com/sumaldevservices-alt/Helix/main/install.sh | bash
```

### Windows (PowerShell)

```powershell
irm https://raw.githubusercontent.com/sumaldevservices-alt/Helix/main/install.ps1 | iex
```

The installer downloads the source into `~/.helix/app`, creates a `helix` launcher in `~/.helix/bin`, adds that folder to your `PATH`, and runs the interactive setup wizard when a terminal is available. Open a new terminal after installation (or `source ~/.bashrc`), then type:

```bash
helix
```

If Python 3.10+ is missing, install it first:

```bash
# macOS with Homebrew
brew install python

# Debian / Ubuntu / WSL2
sudo apt update && sudo apt install python3
```

### Manual install (optional)

If you prefer a regular checkout:

```bash
git clone https://github.com/sumaldevservices-alt/Helix.git
cd Helix
python3 -m pip install --user .
helix
```

On Windows use `py -3 -m pip install --user .` instead. If `helix` is not found, add Python's user scripts directory to `PATH` and reopen the terminal. Some older Linux distributions ship Python below 3.10; install a newer release first. On Android Termux, install `pkg install git python` and run the same manual steps with `python -m pip install --user .`.

### Updating

```bash
helix update                # updates the installer-managed copy in ~/.helix/app
```

### Start chatting or use a command

After installation, the same short command works from any folder:

```bash
helix                       # setup on first run; chat after setup
helix setup                 # rerun the setup wizard
helix chat --session project-work
```

The setup wizard asks you to choose a provider and model, accepts the API key at a hidden prompt, and verifies the connection before saving settings. The current directory is the default workspace for file tools. Start Helix from your project folder, or pass `--workspace "/path/to/project"` to use another one.

### Try a one-shot request without the wizard

For example, use OpenRouter by setting its key in your shell:

```bash
export OPENROUTER_API_KEY="your-key"
helix ask \
  --provider openrouter \
  --model openai/gpt-4o-mini \
  "Summarise this project"
```

In PowerShell, set the key with `$env:OPENROUTER_API_KEY = "your-key"` and run the command with `helix`.

## What Helix can do

| Capability | Details |
| --- | --- |
| Hermes-style terminal UI | Gold-on-dark theme, hero banner, transcript rules, Markdown rendering, one-line tool rows with timing, live spinner and per-turn footer. |
| One-command installer | `install.sh` / `install.ps1` download Helix, add a `helix` launcher to PATH, launch setup and support `helix update`. |
| Live streaming | Answers stream token by token from OpenAI-compatible, Anthropic and Gemini endpoints (`stream` setting, on by default). |
| Input shortcuts | `@path` attaches workspace files, `!command` runs a shell command, and a trailing `\` continues a prompt on the next line. |
| Multiple providers | Built-in options for Anthropic, Gemini, OpenAI, OpenRouter, Groq, Mistral, DeepSeek, xAI, and Ollama, plus other OpenAI-compatible APIs through `custom`. |
| Workspace tools | Read, write, append, edit (`replace_in_file`), list and search files within the chosen workspace; search the web (`web_search`) and fetch text from HTTP(S) URLs. |
| Sub-agents | `delegate_task` hands a self-contained side task to an isolated worker loop and returns only its report. |
| MCP tools | Connect stdio Model Context Protocol servers; their tools appear as `mcp_<server>_<tool>`. |
| Optional shell | Shell commands are opt-in and approval-gated by default. |
| Sessions | Save and resume conversations, inspect them, export them, search across them (`helix search` or `/search`), or delete them. |
| Context compaction | `/compact` (and automatic compaction for very long histories) summarizes older messages to keep the context small. |
| Telegram gateway | `helix gateway telegram` long-polls a bot and keeps one saved session per chat. |
| Images | Attach local JPEG, PNG, GIF, or WebP images to requests. |
| Agent Skills | Browse and install curated skills, create local skills, and review drafts before activating them. |
| Persistent memory | Keep agent notes and user preferences in local Markdown files. |
| Scheduled jobs | Run recurring prompts with retries, timeouts, history, and concurrent workers. |
| JSON output | Use `ask --json` for machine-readable output and scripts. |

## How it works

```mermaid
flowchart LR
    CLI["Helix CLI"] --> AGENT["Agent loop"]
    AGENT --> MODEL["Configured model provider"]
    AGENT --> FILES["Workspace file and web tools"]
    AGENT --> STATE["Local sessions, skills, memory, and jobs"]
    AGENT -. "opt-in · approval required" .-> SHELL["Shell commands"]

    classDef core fill:#17172b,stroke:#8b7cf6,color:#f8fafc,stroke-width:1.5px
    classDef local fill:#10212a,stroke:#54c9d8,color:#e5f7fa,stroke-width:1px
    classDef guarded fill:#241a20,stroke:#c47b88,color:#fae9ec,stroke-width:1px
    class CLI,AGENT core
    class MODEL,FILES,STATE local
    class SHELL guarded
```

## Providers

Run `helix providers` to see the built-in presets and their current default models.

### Built-in presets

| Provider | API key environment variable | API |
| --- | --- | --- |
| `anthropic` (`claude`) | `ANTHROPIC_API_KEY` | Anthropic Messages |
| `gemini` (`google`) | `GEMINI_API_KEY` | Gemini `generateContent` |
| `openai` (`chatgpt`) | `OPENAI_API_KEY` | OpenAI Chat Completions |
| `openrouter` | `OPENROUTER_API_KEY` | OpenAI-compatible |
| `groq` | `GROQ_API_KEY` | OpenAI-compatible |
| `mistral` | `MISTRAL_API_KEY` | OpenAI-compatible |
| `deepseek` | `DEEPSEEK_API_KEY` | OpenAI-compatible |
| `xai` | `XAI_API_KEY` | OpenAI-compatible |
| `ollama` (`local`) | Not required | Local OpenAI-compatible endpoint |
| `custom` | `HELIX_API_KEY` | Any compatible endpoint |

### More compatible endpoints

Helix's `custom` provider can connect to other services that expose OpenAI-compatible Chat Completions APIs. Examples:

| Service | Documentation |
| --- | --- |
| NVIDIA NIM | [OpenAI-compatible API](https://docs.nvidia.com/nim/large-language-models/reference/api-reference) |
| Together AI | [OpenAI compatibility](https://docs.together.ai/docs/inference/openai-compatibility) |
| Fireworks AI | [OpenAI compatibility](https://docs.fireworks.ai/tools-sdks/openai-compatibility) |
| Cerebras | [OpenAI compatibility](https://inference-docs.cerebras.ai/resources/openai) |

To use one, copy its base URL and model ID from that provider, then configure the generic connector:

```bash
export HELIX_API_KEY="your-provider-key"
helix ask \
  --provider custom \
  --base-url "https://api.example.com/v1" \
  --model "provider/model-id" \
  "Explain the main modules in this repository"
```

The custom adapter sends requests to `/chat/completions`. Endpoint and model support for function calling, images, and individual request parameters varies; choose a compatible model if you need those features. Ollama requires a running local server and a model available to that server.

You can also choose a built-in provider and model directly:

```bash
export OPENAI_API_KEY="your-key"
helix ask \
  --provider openai \
  --model gpt-4o-mini \
  "Explain the main modules in this repository"
```

## Images

Use a vision-capable model and attach one or more local image files. Each file can be up to 7 MiB.

```bash
helix ask \
  --provider openai --model gpt-4o-mini \
  --image ./photos/receipt.jpg \
  "Read the date and total from this receipt"
```

Supported formats are JPEG, PNG, GIF, and WebP. In interactive chat, use `/image PATH` to queue an image for the next prompt; use `/image clear` to clear the queue. Image support depends on the provider endpoint and model.

## Skills, memory, and project context

### Skills

Helix can discover Agent Skills stored as `SKILL.md` files. Browse the built-in catalog, inspect a skill, and install a skill or bundle into the current workspace:

```bash
helix skills catalog
helix skills catalog code-review
helix skills install code-review
helix skills install --bundle starter
helix skills list
```

Available bundles are `starter`, `engineering`, `research`, and `complete`. Helix validates skills before installation and does not replace an existing skill implicitly. To create a local skill, use `helix skills new NAME --description "Use when ..."`.

After some successful multi-tool tasks, Helix may offer to save a reusable procedure as an inactive draft. Review drafts and activate them explicitly:

```bash
helix skills drafts
helix skills drafts NAME
helix skills approve NAME
```

Use `--replace` with `skills approve` only when you intend to replace an installed skill. Drafts do not affect the active skill set until approved.

### Memory and project context

Persistent notes are stored as plain Markdown under `~/.helix` (or `$HELIX_HOME`):

- `MEMORY.md` stores notes written by the agent with `remember`.
- `USER.md` stores user preferences and facts written with `remember_user`.

The agent can also read `HELIX.md`, `AGENTS.md`, and `.helix/context.md` from the workspace as project context. Use `helix memory` to view the memory files and their locations.

## Recurring jobs

Create a recurring job to run a prompt through the configured provider and workspace:

```bash
helix jobs add workspace-review \
  --every 6h \
  --retries 3 \
  --retry-backoff 2m \
  --timeout 30m \
  --workspace /path/to/project \
  --prompt "Review recent changes and summarize important issues"

helix jobs list
helix scheduler
```

Manage a job with `pause`, `resume`, `run`, `cancel`, `history`, or `remove`:

```bash
helix jobs pause workspace-review
helix jobs run workspace-review
helix jobs history workspace-review
```

Intervals use positive integer seconds, minutes, hours, or days, such as `30s`, `15m`, `2h`, or `1d`. The first run is scheduled one interval after creation. Jobs and run history are stored under `~/.helix/jobs/`.

- Retries are optional, with up to 10 additional attempts after a failure. The default is no retries; the default backoff is one minute.
- A timeout can be set from one second to 30 days. Timed-out runs are recorded separately and do not trigger retries.
- The scheduler runs jobs concurrently, with four workers by default. Set `--workers` to choose a limit from 1 to 32.
- If the scheduler is offline, an overdue recurring job runs once when it returns; Helix does not replay every missed interval.
- Unattended jobs cannot approve shell commands. Shell access remains opt-in and approval-gated.

Export definitions to JSON and import them on another host:

```bash
helix jobs export ./job-schedules.json
helix jobs import ./job-schedules.json
```

Exports include schedule definitions, not run history or pending retry state. Imports validate definitions and workspace paths, and refuse name conflicts rather than overwriting existing schedules. The workspace paths in the file must exist on the host where schedules are imported.

The scheduler must remain running for jobs to fire. On Linux, configure it as a systemd service to start after reboot; on macOS or Windows, use the platform's service manager. The service needs the same provider configuration and a writable Helix home directory as your interactive shell.

## Streaming, sub-agents, MCP and search

Answers stream as they arrive for OpenAI-compatible, Anthropic and Gemini providers. Turn streaming off with `helix config set stream false` or `HELIX_STREAM=0` (for example in scripts that parse output).

`delegate_task` lets the agent hand a focused side task to an isolated sub-agent with its own conversation and workspace tools; only the final report returns to the main thread.

Connect Model Context Protocol servers over stdio and their tools become regular Helix tools:

```bash
helix mcp add fs npx -y @modelcontextprotocol/server-filesystem /tmp/demo
helix mcp            # list configured servers and their tools
helix mcp remove fs
```

Search saved sessions from the shell or inside chat:

```bash
helix search "kubernetes deploy"
```

```text
❯ /search kubernetes deploy
❯ /compact
```

`web_search` uses DuckDuckGo's HTML endpoint and returns titles, links and snippets; `replace_in_file` applies exact-match edits inside the workspace.

Run Helix from Telegram with long polling — one saved session per chat, `/new` starts fresh:

```bash
export TELEGRAM_BOT_TOKEN="123456:ABC..."
helix gateway telegram
```

The gateway token can also live under `gateway.telegram.token_env` or `gateway.telegram.token` in `config.json`.

## Configuration

Settings are stored in `~/.helix/config.json`; set `HELIX_HOME` to use another directory. Run the setup wizard or update individual settings from the CLI:

```bash
helix config set provider openai
helix config set model gpt-4o-mini
helix config
```

Environment variables can configure provider, model, API key, base URL, tool limits, temperature, system prompt, shell access, terminal output, and streaming (`HELIX_STREAM=0` disables streaming). Provider-specific key variables are listed above. API keys are masked in `config` and `doctor` output. On POSIX systems, keys saved by the setup wizard are stored in a file restricted to the owner.

Check the current configuration and workspace with:

```bash
helix doctor
helix doctor --ping
```

`--ping` sends a small request to the configured provider.

## Docker

Build and run the included image, mounting the workspace and a persistent data volume:

```bash
docker build -t helix .
docker run --rm -it \
  -e ANTHROPIC_API_KEY="$ANTHROPIC_API_KEY" \
  -v "$PWD:/workspace" \
  -v helix-data:/data/helix \
  helix ask "Summarise the project" --session docker-demo
```

The container entry point is `python -m helix`. Mount the project at `/workspace` to use it as the workspace, and keep Helix state in the `helix-data` volume.

## Tests

Run the offline test suite from the repository root:

```bash
python3 -m unittest discover -s tests -v
```

The tests cover provider request and response handling, live SSE streaming over a local HTTP server, workspace tools and path boundaries, agent tool loops, sessions and session search, context compaction, sub-agents, the MCP client, the Telegram gateway loop, and configuration. They do not make external network requests.

## Safety and privacy

- File tools resolve paths inside the selected workspace and reject paths that escape it.
- The workspace boundary does not restrict shell commands. When enabled, `run_command` runs as your operating-system user and can access files that user can access.
- Shell access is disabled by default. Commands require approval unless you explicitly use `--yes`.
- Prompts and tool output are sent to the provider you selected. Helix does not send them to a separate Helix service.
- Saved sessions are plain JSON and may contain prompts, model replies, tool output, and attached image data. Treat them as private conversation logs.
- Images are sent to the configured provider as part of the request. Provider data handling depends on your account and that provider's terms.
- `fetch_url` makes a plain HTTP(S) GET request to the URL you provide.
- `web_search` sends your query to DuckDuckGo's HTML endpoint. MCP servers you configure run as local processes with the permissions of your user; only add servers you trust. The Telegram gateway sends your prompts to the provider you configured in Helix.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `no API key set` | Set the environment variable for your provider, or run `helix setup`. |
| HTTP 401 / authentication failure | Confirm the key belongs to the selected provider; then run `helix doctor --ping`. |
| Unknown model or rejected request | Use a model ID and parameters supported by that provider's endpoint. OpenAI-compatible services can differ. |
| Python not installed or `helix` not found | Python 3.10+ is required. On Windows, install Python and rerun the one-time install; if `helix` is not found, add Python's user `Scripts` folder to `PATH`. |
| Setup says it needs a terminal | Run `helix setup` from an interactive terminal; the key prompt is intentionally hidden. |

## License

Helix is licensed under the [MIT License](LICENSE).

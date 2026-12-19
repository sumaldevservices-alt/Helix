# Helix setup guide

Helix is a Python command-line AI agent. This guide takes you from a fresh checkout to a working chat, including image input, optional local models, saved sessions and common fixes.

## 1. Requirements

- Python 3.10 or newer (`python3 --version`)
- An internet connection for hosted providers, or a running local Ollama server
- A provider account and API key for hosted models

Helix uses only Python's standard library at runtime. The one-time package install registers the short `helix` command; Python 3.10+ is still required to run it.

## 2. Get the source and install the command

The fastest way is the one-line installer. It downloads Helix into `~/.helix/app`, adds a `helix` launcher to `~/.helix/bin`, updates your shell `PATH`, and starts the setup wizard. No manual `cd` or `pip install` is needed:

```bash
curl -fsSL https://raw.githubusercontent.com/sumaldevservices-alt/Helix/main/install.sh | bash
```

On Windows PowerShell:

```powershell
irm https://raw.githubusercontent.com/sumaldevservices-alt/Helix/main/install.ps1 | iex
```

If you prefer a manual checkout instead:

```bash
git clone https://github.com/sumaldevservices-alt/Helix.git
cd Helix
python3 --version
python3 -m pip install --user .
helix --version
helix
```

The first bare `helix` command opens setup. After you configure a provider, bare `helix` starts chat; use `helix setup` to change providers later. Update an installer-managed copy at any time with `helix update`. If the command is not found, open a new terminal (the installer edits your shell rc file) or add Python's user scripts directory to `PATH`. The current directory is Helix's default workspace: file tools stay inside that directory. To work on another folder, pass `--workspace /path/to/project`.

## 3. Choose and configure a provider

For an interactive first-run wizard, run:

```bash
helix setup
```

Choose a provider and model, enter any API key at the hidden prompt, and Helix checks the connection before saving settings. A failed check leaves the existing configuration unchanged. The wizard also reports installed skills and whether the persistent memory files exist without printing their contents. Run `helix setup` again whenever you want to change providers. On POSIX systems, saved config files are restricted to owner-only permissions.

Helix supports Anthropic, OpenAI, Gemini and OpenAI-compatible services. Create an API key with the provider you choose:

- [Anthropic Console](https://console.anthropic.com/settings/keys) — `ANTHROPIC_API_KEY`
- [OpenAI API keys](https://platform.openai.com/api-keys) — `OPENAI_API_KEY`
- [Google AI Studio](https://aistudio.google.com/app/apikey) — `GEMINI_API_KEY`
- [OpenRouter keys](https://openrouter.ai/keys) — `OPENROUTER_API_KEY`

Model catalogs: [Anthropic](https://platform.claude.com/docs/en/models/overview), [Gemini](https://aistudio.google.com/docs/models), and [OpenAI](https://developers.openai.com/api/docs/models). Model IDs, access and pricing change; choose a model supported by the endpoint Helix uses (Anthropic Messages, Gemini `generateContent`, or OpenAI-compatible Chat Completions).

Set the key in your current shell, then make a test request. Example for Anthropic:

```bash
export ANTHROPIC_API_KEY="your-key"
helix doctor --ping
helix ask "Reply with a short hello"
```

For OpenAI or Gemini, set that provider's key and choose it explicitly (or save it as the default):

```bash
export OPENAI_API_KEY="your-key"
helix ask --provider openai --model gpt-4o-mini "Reply with a short hello"

export GEMINI_API_KEY="your-key"
helix ask --provider gemini --model gemini-3.5-flash-lite "Reply with a short hello"
```

On Windows PowerShell, set a key for the current terminal with `$env:OPENAI_API_KEY = "your-key"`. Do not commit keys or paste them into shared logs. Helix masks keys in `config` and `doctor` output.

To use another OpenAI-compatible service, choose its provider preset or supply the endpoint and model:

```bash
export HELIX_API_KEY="your-key"
helix ask --provider custom --base-url https://api.example.com/v1 --model model-name "Hello"
```

See `helix providers` for supported presets and environment variable names. Ollama does not need a hosted API key; install and start Ollama separately, pull a model, then run `helix ask --provider ollama --model llama3.1 "Hello"`. For image input, use a vision-capable model and an Ollama/API version that supports image inputs.

### Save your defaults

Settings can be saved to `~/.helix/config.json`:

```bash
helix config set provider openai
helix config set model gpt-4o-mini
helix config
```

The provider-specific environment variable remains the recommended place for API keys. Environment variables override values in the config file. Use `HELIX_HOME` to move Helix's config, sessions and memory to another directory.

## 4. Ask questions and use tools

One-shot question:

```bash
helix ask "Summarise the files in this workspace"
```

Interactive session:

```bash
helix chat --session project-work
```

The agent can read and write files in its workspace, search for files, and fetch web pages. Shell access is disabled by default. Enable it only when needed; Helix asks before running each shell command in an interactive terminal:

```bash
helix chat --allow-shell
```

Use `--yes` only when you intentionally want to auto-approve shell commands. See `helix --help` and `helix chat`'s `/help` command for the available controls.

### Browse and install skills

Helix includes a curated Agent Skills catalog. Browse descriptions, prerequisites and bundles, inspect a skill's full instructions, then install a single skill or bundle into the current workspace:

```bash
helix skills catalog
helix skills catalog code-review
helix skills install code-review
helix skills install --bundle starter
helix skills list
```

Available bundles are `starter`, `engineering`, `research` and `complete`. Built-in skills are validated before installation, and Helix will not overwrite an existing skill. Skills already in `.helix/skills/`, `.claude/skills/` and `~/.helix/skills/` remain discoverable.

In interactive `ask` and `chat`, Helix can offer a skill draft after a successful task that used multiple tools. The extra model request receives only the successful tool names and their order; it does not receive the task text, tool arguments or outputs, or image attachments. Helix displays a candidate and asks before saving it under `~/.helix/skill-drafts/`; the draft is inactive until you explicitly approve it:

```bash
helix skills drafts
helix skills drafts NAME
helix skills approve NAME
helix skills approve NAME --replace  # required to replace an installed skill
helix skills discard NAME
```

Drafts are validated before saving, when reviewed, and again before activation. A replacement never happens without the explicit `--replace` flag.

### Stream answers, delegate work, connect MCP and search sessions

Answers stream live by default. Disable it with `helix config set stream false` or `HELIX_STREAM=0`.

While chatting, `/search QUERY` searches saved sessions and `/compact` summarizes older messages when the conversation gets long. `delegate_task` lets the model hand a focused side task to an isolated sub-agent. The agent can also use `web_search` and `replace_in_file` alongside the file tools.

Connect stdio MCP servers so their tools show up as `mcp_<server>_<tool>`:

```bash
helix mcp add fs npx -y @modelcontextprotocol/server-filesystem /tmp/demo
helix mcp
helix mcp remove fs
```

Run Helix from Telegram (long polling, one saved session per chat):

```bash
export TELEGRAM_BOT_TOKEN="123456:ABC..."
helix gateway telegram
```

### Open the browser UI

Run Helix as a local web app with the same streaming answers, inline tool cards, Markdown rendering and saved sessions:

```bash
helix web                                   # http://127.0.0.1:8765, opens your browser
helix web --port 9000 --workspace ~/project
helix web --host 127.0.0.1 --no-open        # print the URL without launching a browser
```

The UI is served entirely from `helix/webui.py` (no CDN, no build step) and has no login screen; keep it on `127.0.0.1` unless you trust everyone who can reach the address.

### Schedule recurring jobs

Create a persistent job and leave the scheduler running on the host:

```bash
helix jobs add workspace-review --every 6h \
  --retries 3 --retry-backoff 2m --timeout 30m \
  --workspace /path/to/project \
  --prompt "Review recent changes and summarize important issues"
helix jobs list
helix jobs export ./job-schedules.json
helix jobs import ./job-schedules.json
helix scheduler
# Optional: helix scheduler --workers 4 (default 4; allowed 1-32)
```

Manage it with `jobs pause`, `jobs resume`, `jobs run` (run now), `jobs cancel` (cancel its active run), `jobs history` or `jobs remove`. Set `--retries N` for up to 10 additional attempts after failure (default: 0), and `--retry-backoff INTERVAL` for the delay (1 second to 30 days; default: 1 minute). Each attempt is recorded with its status, output and link to the previous attempt; `jobs list` identifies whether the next action is a retry or the regular schedule. Retry state persists across restarts; cancelled and interrupted runs are not retried. Add `--timeout INTERVAL` to limit a run to a positive duration from 1 second to 30 days (default: unlimited). On timeout, Helix terminates the process tree and records `timed_out` with captured output; timeouts do not trigger retries. Use `jobs export PATH.json` to save portable job definitions and `jobs import PATH.json` on another host. Exports include workspace paths and schedule settings, but not run history or pending retry state. Imports validate names, prompts, intervals and that workspace paths exist; any name conflict or invalid definition rejects the whole batch without overwriting schedules. Exports do not replace an existing file. Schedules and run records are stored under `~/.helix/jobs/`. The host and scheduler must stay online; after downtime an overdue job runs once, rather than replaying every missed interval. Run the scheduler under your OS service manager to keep it alive after logout or reboot; the README includes a systemd example for Linux. For service runs, provide the same provider configuration and writable `HELIX_HOME` to the service account.

## 5. Ask Helix to understand an image

Choose a model that accepts image input, then attach one or more files:

```bash
helix ask --provider openai --model gpt-4o-mini \
  --image ./photos/receipt.jpg "Read the merchant, date and total"

helix ask --provider gemini --model gemini-3.5-flash-lite \
  --image chart.png --image table.webp "Compare the chart and table"
```

You can attach JPEG (`.jpg` / `.jpeg`), PNG, GIF and WebP files. Each image must be at most 7 MiB. Paths are read from the directory where you run Helix; they do not have to be inside the workspace sandbox. In an interactive chat, type `/image PATH` to queue an image for your next prompt; repeat the command to queue more than one, or use `/image clear` to discard the queue. You can also start chat with `--image PATH` to queue an image before the first prompt. `/retry` reuses the image from the last prompt.

Vision support depends on both the provider endpoint and the selected model. If a model rejects an image, choose a vision-capable model for that provider. For OpenAI-compatible services, consult that service's model/API documentation; not every compatible endpoint implements image inputs.

## 6. Sessions and saved data

`--session NAME` saves and resumes conversation history:

```bash
helix ask --session project-work "Remember the project's test command"
helix chat --session project-work
helix sessions list
helix sessions export project-work
```

Sessions, memory and configuration live under `~/.helix` by default. Session JSON stores attached image data as base64 so image context survives retries and resumes; image-heavy sessions can take considerably more disk space. The image is sent to the provider you selected as part of the conversation. Remove a session with `helix sessions delete NAME` when you no longer need it.

## 7. Docker (optional)

The Docker image includes the Helix source and keeps state in `/data/helix`. Mount the project as `/workspace` and pass a provider key:

```bash
docker build -t helix .
docker run --rm -it \
  -e OPENAI_API_KEY="$OPENAI_API_KEY" \
  -v "$PWD:/workspace" -v helix-data:/data/helix \
  helix ask "Summarise the project"
```

To attach an image in Docker, mount its containing folder and pass the mounted path, for example `--image /workspace/photos/receipt.jpg`.

## Troubleshooting

- **`no API key set`:** export the correct provider key in the same terminal where you run Helix, then run `helix doctor`.
- **401 / authentication error:** check the key and provider match; environment variables take precedence over the saved provider selection.
- **Unknown model or rejected image:** use a model enabled for your account that explicitly supports vision input. OpenAI-compatible URLs do not guarantee every capability.
- **Unsupported image type / too large:** use JPEG, PNG, GIF or WebP, under 7 MiB per file.
- **`python3` not found:** install Python 3.10+ and use the executable name provided by your operating system.
- **Run the offline test suite:** `python3 -m unittest discover -s tests -v`.

## Safety and privacy

Images and prompts are sent to the provider selected for your request. Helix does not upload them to a separate Helix service, but provider data handling depends on the provider account and its terms. Treat saved sessions like private conversation logs: they contain prompts, tool output and any attached image data. Shell commands can access files available to your operating-system user; keep shell disabled unless you need it.

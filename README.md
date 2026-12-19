<p align="center">
  <img src="assets/readme-banner.svg" alt="Helix: a tool-using AI agent for your terminal workspace" width="100%" />
</p>

<p align="center">
  <a href="#quick-start">Get started</a> ·
  <a href="#providers">Providers</a> ·
  <a href="#what-helix-can-do">Capabilities</a> ·
  <a href="#recurring-jobs">Scheduled jobs</a>
</p>

## Quick start

Helix has no third-party Python dependencies. Clone the repository and run the setup wizard:

```bash
git clone https://github.com/sumaldevservices-alt/Helix.git
cd Helix
python3 -m helix setup
python3 -m helix chat --session project-work
```

The setup wizard helps choose a provider and model, accepts API keys through a hidden prompt, checks the connection, and saves settings only after a successful check. Run it again to change providers.

For a one-off request, configure a provider key in your shell and run `ask`:

```bash
export ANTHROPIC_API_KEY="your-key"
python3 -m helix ask --workspace . "Summarise this project"
```

For the full setup walkthrough, provider-key links, and troubleshooting, see [SETUP.md](SETUP.md).

## What Helix can do

| Capability | Details |
| --- | --- |
| Multiple providers | Built-in options for Anthropic, Gemini, OpenAI, OpenRouter, Groq, Mistral, DeepSeek, xAI, and Ollama, plus other OpenAI-compatible APIs through `custom`. |
| Workspace tools | Read, write, append, list, and search files within the chosen workspace; fetch text from HTTP(S) URLs. |
| Optional shell | Shell commands are opt-in and approval-gated by default. |
| Sessions | Save and resume conversations, inspect them, export them, or delete them. |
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

Run `python3 -m helix providers` to see the built-in presets and their current default models.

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
python3 -m helix ask \
  --provider custom \
  --base-url "https://api.example.com/v1" \
  --model "provider/model-id" \
  "Explain the main modules in this repository"
```

The custom adapter sends requests to `/chat/completions`. Endpoint and model support for function calling, images, and individual request parameters varies; choose a compatible model if you need those features. Ollama requires a running local server and a model available to that server.

You can also choose a built-in provider and model directly:

```bash
export OPENAI_API_KEY="your-key"
python3 -m helix ask \
  --provider openai \
  --model gpt-4o-mini \
  "Explain the main modules in this repository"
```

## Images

Use a vision-capable model and attach one or more local image files. Each file can be up to 7 MiB.

```bash
python3 -m helix ask \
  --provider openai --model gpt-4o-mini \
  --image ./photos/receipt.jpg \
  "Read the date and total from this receipt"
```

Supported formats are JPEG, PNG, GIF, and WebP. In interactive chat, use `/image PATH` to queue an image for the next prompt; use `/image clear` to clear the queue. Image support depends on the provider endpoint and model.

## Skills, memory, and project context

### Skills

Helix can discover Agent Skills stored as `SKILL.md` files. Browse the built-in catalog, inspect a skill, and install a skill or bundle into the current workspace:

```bash
python3 -m helix skills catalog
python3 -m helix skills catalog code-review
python3 -m helix skills install code-review
python3 -m helix skills install --bundle starter
python3 -m helix skills list
```

Available bundles are `starter`, `engineering`, `research`, and `complete`. Helix validates skills before installation and does not replace an existing skill implicitly. To create a local skill, use `python3 -m helix skills new NAME --description "Use when ..."`.

After some successful multi-tool tasks, Helix may offer to save a reusable procedure as an inactive draft. Review drafts and activate them explicitly:

```bash
python3 -m helix skills drafts
python3 -m helix skills drafts NAME
python3 -m helix skills approve NAME
```

Use `--replace` with `skills approve` only when you intend to replace an installed skill. Drafts do not affect the active skill set until approved.

### Memory and project context

Persistent notes are stored as plain Markdown under `~/.helix` (or `$HELIX_HOME`):

- `MEMORY.md` stores notes written by the agent with `remember`.
- `USER.md` stores user preferences and facts written with `remember_user`.

The agent can also read `HELIX.md`, `AGENTS.md`, and `.helix/context.md` from the workspace as project context. Use `python3 -m helix memory` to view the memory files and their locations.

## Recurring jobs

Create a recurring job to run a prompt through the configured provider and workspace:

```bash
python3 -m helix jobs add workspace-review \
  --every 6h \
  --retries 3 \
  --retry-backoff 2m \
  --timeout 30m \
  --workspace /path/to/project \
  --prompt "Review recent changes and summarize important issues"

python3 -m helix jobs list
python3 -m helix scheduler
```

Manage a job with `pause`, `resume`, `run`, `cancel`, `history`, or `remove`:

```bash
python3 -m helix jobs pause workspace-review
python3 -m helix jobs run workspace-review
python3 -m helix jobs history workspace-review
```

Intervals use positive integer seconds, minutes, hours, or days, such as `30s`, `15m`, `2h`, or `1d`. The first run is scheduled one interval after creation. Jobs and run history are stored under `~/.helix/jobs/`.

- Retries are optional, with up to 10 additional attempts after a failure. The default is no retries; the default backoff is one minute.
- A timeout can be set from one second to 30 days. Timed-out runs are recorded separately and do not trigger retries.
- The scheduler runs jobs concurrently, with four workers by default. Set `--workers` to choose a limit from 1 to 32.
- If the scheduler is offline, an overdue recurring job runs once when it returns; Helix does not replay every missed interval.
- Unattended jobs cannot approve shell commands. Shell access remains opt-in and approval-gated.

Export definitions to JSON and import them on another host:

```bash
python3 -m helix jobs export ./job-schedules.json
python3 -m helix jobs import ./job-schedules.json
```

Exports include schedule definitions, not run history or pending retry state. Imports validate definitions and workspace paths, and refuse name conflicts rather than overwriting existing schedules. The workspace paths in the file must exist on the host where schedules are imported.

The scheduler must remain running for jobs to fire. On Linux, run it under a service manager such as systemd to start it after reboot. A systemd example and further operational details are in [SETUP.md](SETUP.md).

## Configuration

Settings are stored in `~/.helix/config.json`; set `HELIX_HOME` to use another directory. Run the setup wizard or update individual settings from the CLI:

```bash
python3 -m helix config set provider openai
python3 -m helix config set model gpt-4o-mini
python3 -m helix config
```

Environment variables can configure provider, model, API key, base URL, tool limits, temperature, system prompt, shell access, and terminal output. Provider-specific key variables are listed above. API keys are masked in `config` and `doctor` output. On POSIX systems, keys saved by the setup wizard are stored in a file restricted to the owner.

Check the current configuration and workspace with:

```bash
python3 -m helix doctor
python3 -m helix doctor --ping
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

The tests cover provider request and response handling, workspace tools and path boundaries, agent tool loops, sessions, and configuration. They do not make network requests.

## Safety and privacy

- File tools resolve paths inside the selected workspace and reject paths that escape it.
- The workspace boundary does not restrict shell commands. When enabled, `run_command` runs as your operating-system user and can access files that user can access.
- Shell access is disabled by default. Commands require approval unless you explicitly use `--yes`.
- Prompts and tool output are sent to the provider you selected. Helix does not send them to a separate Helix service.
- Saved sessions are plain JSON and may contain prompts, model replies, tool output, and attached image data. Treat them as private conversation logs.
- Images are sent to the configured provider as part of the request. Provider data handling depends on your account and that provider's terms.
- `fetch_url` makes a plain HTTP(S) GET request to the URL you provide.

## License

Helix is licensed under the [MIT License](LICENSE).

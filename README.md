<div align="center">

<img src="https://raw.githubusercontent.com/sumaldevservices-alt/Helix/main/assets/hero.svg" width="100%" alt="Helix — multi-provider AI agent" />

<a href="https://github.com/sumaldevservices-alt/Helix">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=22&duration=2800&pause=1000&color=C084FC&center=true&vCenter=true&width=720&lines=Anthropic+%C2%B7+OpenAI+%C2%B7+Gemini+%C2%B7+OpenRouter;Groq+%C2%B7+Mistral+%C2%B7+DeepSeek+%C2%B7+xAI+%C2%B7+Ollama;One+CLI+agent+with+file+%26+web+tools;Sessions+%C2%B7+approvals+%C2%B7+animated+terminal+UI;Pure+Python+stdlib+%E2%80%94+zero+dependencies" alt="Typing SVG" />
</a>

<br/>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Anthropic](https://img.shields.io/badge/Anthropic-Claude-d97757?style=for-the-badge&logo=anthropic&logoColor=white)](https://docs.anthropic.com/en/api/messages)
[![OpenAI](https://img.shields.io/badge/OpenAI-compatible-412991?style=for-the-badge&logo=openai&logoColor=white)](https://platform.openai.com/docs/api-reference)
[![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev)
[![Dependencies](https://img.shields.io/badge/Dependencies-None-brightgreen?style=for-the-badge)](.)
[![License](https://img.shields.io/badge/License-MIT-F5A623?style=for-the-badge&logo=open-source-initiative&logoColor=white)](LICENSE)

<p><b>Helix is a big, dependency-free AI agent for your terminal: one CLI that talks to Anthropic, OpenAI, Gemini and every OpenAI-compatible API, calls tools in a sandboxed workspace, remembers sessions, asks before running shell commands — and does it all with animated colours, spinners and a typewriter reply.</b></p>

</div>

## 🖼️ Preview

<div align="center">
  <img src="https://raw.githubusercontent.com/sumaldevservices-alt/Helix/main/assets/demo.svg" width="100%" alt="Helix chat preview — a tool-using session" />
</div>

<img src="https://user-images.githubusercontent.com/74038190/212284100-561aa473-3905-4a80-b561-0d28506553ee.gif" width="100%" height="2" alt="Divider" />

## ✨ Why Helix

| | What you get |
| :--- | :--- |
| 🧠 **Every major API key** | Native adapters for **Anthropic Messages API**, **Google Gemini** `generateContent`, and **every OpenAI-compatible endpoint**: OpenAI, OpenRouter, Groq, Mistral, DeepSeek, xAI, local Ollama (`/v1`) and any custom `--base-url`. |
| 🔧 **Real tool loop** | The agent can `read_file`, `write_file`, `append_file`, `list_dir`, `search_files` (glob) and `fetch_url` (http/https text) — all workspace-sandboxed, every path checked to stay inside your project folder. |
| 🐚 **Shell, opt-in** | `run_command` only exists when you enable it (`--allow-shell` / `allow_shell`), always needs approval (or `--yes`), and returns the exit code + output. |
| 🗂️ **Sessions** | `--session NAME` saves every exchange to `~/.helix/sessions/NAME.json`; `helix sessions list` / `show` / `export` / `delete`, and `/save`, `/load` inside chat. |
| 🧠 **Skills (agentskills.io)** | Drop a `SKILL.md` into `.helix/skills/<name>/`, `.claude/skills/<name>/` or `~/.helix/skills/<name>/`; the model sees a compact catalogue and calls `load_skill` only when a task matches. Manage with `helix skills list` / `show` / `new`. |
| 💾 **Persistent memory** | The agent can `remember` its own notes (`~/.helix/MEMORY.md`) and `remember_user` facts about you (`~/.helix/USER.md`); both load into the system prompt of every session. Show them with `helix memory`. |
| 📄 **Project context** | `HELIX.md`, `AGENTS.md` and `.helix/context.md` in the workspace are read into the system prompt automatically, every session. |
| 🔁 **Retries with backoff** | Network errors, `429` and `5xx` responses are retried 3 times with exponential backoff; `400`/`401` fail fast. |
| 🎨 **Animated terminal UI** | Gradient-sweeping ASCII banner, braille spinner with cycling colours, typewriter replies, coloured tool cards, `NO_COLOR` respected, and `--json` for clean pipelines. |
| 🧩 **Zero dependencies** | Pure Python 3.10+ standard library. No SDKs, no pip install of clients — `urllib`, `json`, `argparse`, `subprocess`. |
| 🔐 **Key hygiene** | API keys are never printed: `helix config` and `helix doctor` mask them (`sk-a…7890`) and show where the key came from (`flag`, `config file`, `env:ANTHROPIC_API_KEY`). |
| 🩺 **Doctor** | `helix doctor` checks config, provider resolution, key source, workspace and tools; add `--ping` to send a tiny `pong` request to verify the key end to end. |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    CLI["🖥️ helix CLI<br/>ask · chat · config"] --> CFG["⚙️ config.py<br/>settings + env + resolve"]
    CFG --> REG["🔌 providers/__init__.py<br/>presets + build_provider"]
    REG --> A["🟠 AnthropicProvider"]
    REG --> G["🔵 GeminiProvider"]
    REG --> O["⚪ OpenAICompatProvider<br/>OpenAI · OpenRouter · Groq · Mistral<br/>DeepSeek · xAI · Ollama · custom"]
    CLI --> AG["🧠 Agent loop<br/>agent.py"]
    AG --> P["provider.complete()"]
    AG --> T["🛠️ ToolRegistry<br/>fs · web · shell"]
    T --> FS["📁 workspace sandbox"]
    T --> SH["🐚 run_command<br/>(approval + opt-in)"]
    CLI --> S["🗂️ SessionStore<br/>~/.helix/sessions/*.json"]
```

```text
Helix/
├── helix/
│   ├── __init__.py        # version
│   ├── __main__.py        # python -m helix
│   ├── cli.py             # ask · chat · providers · tools · config · sessions · doctor
│   ├── config.py          # Settings, env + config resolution, key source tracking
│   ├── ui.py              # banner, gradient, Spinner, typewriter, tool cards
│   ├── agent.py           # the model ↔ tool loop with approvals
│   ├── skills.py          # agentskills.io SKILL.md discovery + catalogue
│   ├── memory.py          # MEMORY.md, USER.md + project context files
│   ├── prompt.py          # builds the full system prompt
│   ├── sessions.py        # JSON session store (save/load/list/export/delete)
│   ├── providers/
│   │   ├── base.py        # Message, Turn, ToolCall, BaseProvider, HTTP + errors
│   │   ├── anthropic.py   # Anthropic /v1/messages adapter
│   │   ├── gemini.py      # Gemini /v1beta/models/…:generateContent adapter
│   │   ├── openai_compat.py # /chat/completions adapter
│   │   └── __init__.py    # PRESETS, aliases, build_provider()
│   └── tools/
│       ├── __init__.py    # Tool, ToolRegistry, schemas
│       ├── fs.py          # read_file · write_file · append_file · list_dir · search_files
│       ├── shell.py       # run_command (approval gated)
│       └── web.py         # fetch_url
├── tests/test_helix.py    # providers · tools · agent · sessions · config
├── requirements.txt       # no third-party dependencies
├── Dockerfile
└── README.md
```

---

## ⚡ Quick Start

```bash
git clone https://github.com/sumaldevservices-alt/Helix.git
cd Helix
python3 -m helix --version
```

Pick any provider key and go:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python3 -m helix ask "summarise the README in this repo" --session repo-demo

# or OpenAI-compatible (OpenAI, OpenRouter, Groq, Mistral, DeepSeek, xAI, Ollama, custom)
export OPENAI_API_KEY=sk-...
python3 -m helix ask --provider openai --model gpt-4o-mini "hello"

# or Gemini
export GEMINI_API_KEY=...
python3 -m helix ask --provider gemini --model gemini-1.5-flash "hello"

# local Ollama needs no key
python3 -m helix ask --provider ollama --model llama3.1 "hello"
```

Or start the animated interactive chat:

```bash
python3 -m helix chat --session work
```

---

## 🔌 Providers

`python3 -m helix providers` lists everything; the table below is the short version.

| Provider | API key env var | Default model | Protocol |
| :--- | :--- | :--- | :--- |
| `anthropic` (`claude`) | `ANTHROPIC_API_KEY` | `claude-sonnet-4-5` | Anthropic Messages API (`/v1/messages`) |
| `openai` (`chatgpt`) | `OPENAI_API_KEY` | `gpt-4o-mini` | OpenAI `/chat/completions` |
| `openrouter` | `OPENROUTER_API_KEY` | `openai/gpt-4o-mini` | OpenAI-compatible |
| `groq` | `GROQ_API_KEY` | `llama-3.3-70b-versatile` | OpenAI-compatible |
| `mistral` | `MISTRAL_API_KEY` | `mistral-large-latest` | OpenAI-compatible |
| `deepseek` | `DEEPSEEK_API_KEY` | `deepseek-chat` | OpenAI-compatible |
| `xai` | `XAI_API_KEY` | `grok-2-latest` | OpenAI-compatible |
| `gemini` (`google`) | `GEMINI_API_KEY` | `gemini-1.5-flash` | Gemini `generateContent` |
| `ollama` (`local`) | *(none needed)* | `llama3.1` | OpenAI-compatible (`/v1`) |
| `custom` | `HELIX_API_KEY` | *(you pass `--model`)* | Any OpenAI-compatible `--base-url` |

Key lookup order: `--api-key` flag → `api_key` in `~/.helix/config.json` → the provider's env var → `HELIX_API_KEY`. Keys are sent only to the provider URL you configured.

---

## 🛠️ Tools

Tools operate inside one **workspace** folder (the current directory, or `--workspace PATH`). Every path is resolved and must stay inside the workspace — `../` escapes are reported back to the model as a tool error.

| Tool | What it does |
| :--- | :--- |
| 📄 `read_file` | Read a UTF-8 text file (default max 20 000 chars, truncated with a note). |
| ✍️ `write_file` | Create or overwrite a file; parent folders are created automatically. |
| ➕ `append_file` | Append text to the end of a file. |
| 📁 `list_dir` | List folders and files with sizes (max 200 entries). |
| 🔎 `search_files` | Glob search like `**/*.py` (max 200 results, skips dot-files). |
| 🌐 `fetch_url` | Fetch an `http(s)` URL and return its text body (max 20 000 chars). |
| 🧠 `list_skills` / `load_skill` | Only when skills are installed: list the catalogue, or load a skill's full `SKILL.md` body. |
| 💾 `remember` / `remember_user` | Append a durable note to `MEMORY.md` (the agent) or `USER.md` (about you). |
| 🐚 `run_command` | **Opt-in.** Run a shell command in the workspace, timeout 1–600 s (default 60). Returns exit code + stdout/stderr. Needs approval unless `--yes`. |

Enable the shell tool with the `--allow-shell` flag, `HELIX_ALLOW_SHELL=true`, or `helix config set allow_shell true`. In `chat` you can toggle it live with `/shell on|off`.

---

## 🧠 Skills, memory & context

Helix has a small, transparent learning loop — everything is plain Markdown you can read and edit.

**Project context.** If the workspace has a `HELIX.md`, `AGENTS.md` or `.helix/context.md` file, its contents (up to 4000 characters) are added to the system prompt on every session — project conventions, commands, "always do X" rules.

**Skills (agentskills.io standard).** A skill is one folder with one `SKILL.md` (front-matter `name` + `description`, then the instructions):

```text
.helix/skills/secure-code-review/SKILL.md     # created by `helix skills new`
.claude/skills/secure-code-review/SKILL.md      # where DevSkills installs them
~/.helix/skills/secure-code-review/SKILL.md     # shared across every project
```

```bash
helix skills new secure-code-review --description "Use when reviewing code for security bugs"
helix skills list
helix skills show secure-code-review
```

The model gets a compact catalogue (`- name: description`) in its system prompt and calls the **`load_skill`** tool only when a task matches — the full process and its **"do not"** rules are then loaded on demand. `list_skills` lists them inside the agent loop too.

**Memory.** Two durable notes files live under `~/.helix` and are shown to the model in every session:

| File | Written by the tool | What belongs there |
| :--- | :--- | :--- |
| `MEMORY.md` | `remember` | The agent's own notes: decisions, how this project is deployed, pitfalls it hit |
| `USER.md` | `remember_user` | Who you are: preferences, stack, timezone, what you're building |

Notes are appended as `- [YYYY-MM-DD] …` lines (max 500 chars each) and read back up to 4000 characters per file. `helix memory` prints both files and their paths. Delete or edit lines in the files directly at any time — no database.

> Skills and memory are prompt content, not sandboxed state: anything an agent writes with `remember` is fed back to the model, so review `MEMORY.md`/`USER.md` if you share them across projects.

---

## 💻 CLI reference

### `helix ask`

```bash
python3 -m helix ask "what files are here?" \
  --session repo-demo \
  --provider anthropic \
  --model claude-sonnet-4-5 \
  --allow-shell --yes \
  --workspace /path/to/project
```

- `--session NAME` loads the session (if it exists) and saves the whole conversation after the turn.
- `--json` prints a single JSON object (`session`, `provider`, `model`, `ok`, `messages`) and disables animation/spinner.
- `--yes` auto-approves shell commands; `--allow-shell` / `--no-shell` override the config for this run.
- Exit code: `0` on success, `1` on a provider error or a declined/failed tool result, `2` on bad arguments, `130` on interrupt.

### `helix chat`

Interactive REPL with the animated banner, spinner and typewriter replies.

| Command | What it does |
| :--- | :--- |
| `/tools` | List tools the agent can call |
| `/skills` | List installed Agent Skills (`SKILL.md`) |
| `/undo` | Remove the last prompt and its replies |
| `/retry` | Re-run the last prompt with the model |
| `/provider NAME` | Switch provider — clears the conversation |
| `/model NAME` | Switch model for the current provider |
| `/shell on\|off` | Enable or disable the shell tool live |
| `/save [NAME]` | Save the conversation as a session (defaults to the current session) |
| `/load NAME` | Load a saved session |
| `/sessions` | List saved sessions |
| `/clear` | Clear the conversation |
| `/help` | Show the command list |
| `/exit` (`/quit`) | Quit (saves the session if one is active) |

### Everything else

| Command | What it does |
| :--- | :--- |
| `helix providers` | Table of providers, env vars, default models and protocol notes |
| `helix tools [--allow-shell]` | Show the tools registered in the current workspace |
| `helix config` | Show settings (API key masked) and where the key came from |
| `helix config set KEY VALUE` | Change `provider`, `model`, `api_key`, `base_url`, `max_steps`, `max_tokens`, `temperature`, `system`, `allow_shell` or `typewriter` |
| `helix config path` | Print the config file path |
| `helix sessions list` | List saved sessions (name, message count, date, model) |
| `helix sessions show NAME` | Print a readable summary of a session |
| `helix sessions export NAME` | Print the session as JSON |
| `helix sessions delete NAME` | Delete a session |
| `helix skills list` | List skills found in the workspace and `~/.helix/skills` |
| `helix skills show NAME` | Print a skill's description, path and `SKILL.md` body |
| `helix skills new NAME --description ...` | Scaffold `.helix/skills/NAME/SKILL.md` + an `examples/` folder |
| `helix memory` | Show the `MEMORY.md` / `USER.md` notes and their paths |
| `helix doctor [--ping]` | Check config, provider, key source, workspace and tools; `--ping` sends a tiny test request |
| `helix version` | Print the version |

---

## ⚙️ Configuration

`~/.helix/config.json` (set `HELIX_HOME` to move it):

```json
{
  "provider": "anthropic",
  "model": null,
  "api_key": null,
  "base_url": null,
  "max_steps": 12,
  "max_tokens": 2048,
  "temperature": 0.7,
  "system": "You are Helix, a careful, tool-using AI agent...",
  "allow_shell": false,
  "typewriter": true
}
```

Environment variables override the file: `HELIX_PROVIDER`, `HELIX_MODEL`, `HELIX_API_KEY`, `HELIX_BASE_URL`, `HELIX_MAX_STEPS`, `HELIX_MAX_TOKENS`, `HELIX_TEMPERATURE`, `HELIX_SYSTEM`, `HELIX_ALLOW_SHELL`, `HELIX_TYPEWRITER` — plus each provider's own key variable from the table above.

> Keep `api_key` out of `config.json` if you share the machine — the env vars are usually the cleaner choice. `helix config` only ever shows a masked key.

---

## 🐳 Docker

```bash
docker build -t helix .
docker run --rm -it \
  -e ANTHROPIC_API_KEY=sk-ant-... \
  -v "$PWD:/workspace" -v helix-data:/data/helix \
  helix ask "list the files here" --session docker-demo
```

Mount your project at `/workspace` (the workspace sandbox) and keep sessions in the `helix-data` volume (`/data/helix`). The image entrypoint is `python -m helix`, so any subcommand works (`docker run … helix providers`).

---

## 🧪 Tests

```bash
python3 -m unittest discover -s tests -v
```

The suite is offline: provider tests subclass the adapters and capture the JSON request they would send, then verify the request shape and the parsing of responses (tool calls included); tool tests use a temp workspace and check sandbox escapes; agent tests drive a scripted fake provider through a tool loop, a declined + auto-approved shell call and a provider error; session and config tests check round-trips, env resolution and key masking. No network is used.

---

## 🔐 Safety notes

- **The workspace is a sandbox for file tools, not for the shell.** `run_command` runs through `/bin/sh -c` in the workspace; it can read anything your user can read. It is opt-in and approval-gated for exactly that reason.
- **Approvals default to deny.** Without a tty or `--yes`, shell calls are declined with a readable message.
- **`fetch_url` is plain GET** with a 100 KB read cap, 20 s timeout and a `Helix/1.0` user agent. Only `http://` and `https://` are allowed.
- **`--allow-shell` overrides the config for one run only** — it is not saved. `/shell off` in `chat` switches the tool off for that session.
- **Sessions contain your prompts, model text and tool output** in plain JSON under `~/.helix/sessions/`. Treat them like shell history.
- **Switching provider mid-chat clears the conversation** — tool-call ids are provider-specific, so old ids would not be valid for the new API.
- **Token usage is not counted by Helix**; check your provider dashboard for spend.
- **Timeouts:** provider requests time out after 120 s; `max_steps` (default 12) bounds the tool loop per prompt.

---

## 🗺️ Roadmap

- [ ] Streaming responses (SSE) for OpenAI-compatible, Anthropic and Gemini providers
- [x] Retry with backoff on 429 / 5xx provider errors
- [x] Per-run `--max-steps` and `--temperature` flags on `ask`
- [x] Skills (agentskills.io `SKILL.md`), persistent `MEMORY.md` / `USER.md` and project context files
- [ ] Session pruning (`helix sessions prune --days N`)
- [ ] Shell: optional `X-Forwarded-For` aware approval prompt & command preview
- [ ] Custom tool plugins dropped into `.helix/tools/*.json` (with a `handlers` module)

---

## 🍳 Recipes

```bash
# 1. Let it read a project's conventions, then run the tests
python3 -m helix ask "read AGENTS.md, run the test suite and fix any failure" \
  --allow-shell --session fix-tests

# 2. Review a change set with the workspace tools
python3 -m helix ask "read src/api.py and list the risky parts of the request parsing" \
  --session review

# 3. Save what it learned for later sessions
python3 -m helix ask "remember our deploy flow: scripts/deploy.sh then systemctl restart app" \
  --session deploy-check

# 4. A local model — no API key, no network
python3 -m helix ask --provider ollama --model llama3.1 "summarise HELIX.md"

# 5. A clean JSON turn for scripts and CI
python3 -m helix ask "list files" --json --yes | jq -r '.messages[-1].content'
```

---

## ❓ FAQ

<details>
<summary><b>Does Helix send my files anywhere else?</b></summary>
<br/>
Only the conversation and tool output go to the provider you chose. File and web tools run locally; <code>fetch_url</code> goes to the URL you ask for.
</details>

<details>
<summary><b>Which providers can I use?</b></summary>
<br/>
Anthropic, OpenAI, Google Gemini and every OpenAI-compatible endpoint (OpenRouter, Groq, Mistral, DeepSeek, xAI, Ollama, custom). Run <code>helix providers</code> for the full table.
</details>

<details>
<summary><b>Can it run shell commands on its own?</b></summary>
<br/>
Only when you opt in with <code>--allow-shell</code>, and every command asks for approval unless you pass <code>--yes</code>. Without a tty, commands are declined.
</details>

<details>
<summary><b>How do skills and memory work?</b></summary>
<br/>
They are plain Markdown files: <code>SKILL.md</code> skills and <code>MEMORY.md</code> / <code>USER.md</code> notes, injected into the system prompt. You can edit or delete them by hand at any time.
</details>

<details>
<summary><b>Do I need any dependencies?</b></summary>
<br/>
No. Python 3.10+ and the standard library are enough — no SDKs, no virtual environment required.
</details>

---

## 🤝 Contributing

1. Fork the repo and create a branch: `git checkout -b feat/my-feature`
2. Keep Helix **stdlib-only**; add tests for any provider parsing or tool change
3. Run `python3 -m unittest discover -s tests -v`
4. Open a Pull Request

---

## 📄 License

MIT — see [LICENSE](LICENSE).

<div align="center">

<a href="https://star-history.com/#sumaldevservices-alt/Helix&Date">
  <img src="https://api.star-history.com/svg?repos=sumaldevservices-alt/Helix&type=Date" alt="Star History Chart" width="600" />
</a>

<br/><br/>

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=11,15,20,24,30&height=110&section=footer&animation=fadeIn" width="100%" alt="Footer" />

<sub>one CLI · every API key · tools that stay in their sandbox ✦</sub>

</div>

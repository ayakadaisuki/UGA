# UGA MCP setup across harnesses

`uga.mcp_server` exposes UGA over MCP stdio. This setup helper generates portable launch descriptions:

- `mcpServers.json`: copy the generated `mcpServers` object into the MCP configuration of Claude Desktop, Cursor, VS Code, or another stdio-capable MCP host.
- `qoder-mcp.json`: a Qoder IDE/Desktop/CLI server entry with absolute interpreter and script paths. Its launcher sets UGA's working directory before serving calls; the project-local `settings.local.json` format can also be generated from this object.
- `dsh-uga-mcp/`: a portable copy of the DSH configuration-only bundle. In DSH, install the copied bundle using your normal local bundle workflow; the generated patch connects `@deepseek-ai/dsh-mcp-client` over stdio.

The generated server command uses the selected Python interpreter and embeds the resolved project path in a small Python bootstrap. It therefore works when a harness starts the process from a different current directory. Pick a Python environment where the UGA checkout's dependencies are installed. No API key or other credential is generated or copied.

## Generate files

From the UGA project root:

```powershell
.\.venv\Scripts\python.exe -B scripts\uga_mcp_setup.py
```

By default, outputs are written to `artifacts/uga-mcp-setup/`. The helper creates a new output set and refuses to overwrite any destination file already present. To direct output elsewhere or select another interpreter:

```powershell
python -B scripts\uga_mcp_setup.py --output C:\Users\you\uga-mcp-setup --python C:\path\to\python.exe
```

Use `--project` if invoking the script from outside the checkout. Generated paths point to that checkout; copying the bundle directory to another machine does not copy UGA itself. For a portable deployment, place the checkout and its Python environment at their destination first, then generate configuration there using that machine's paths.

The helper does not read or edit the project's existing `.mcp.json`, Qoder profile, DSH profile, or any host configuration. It writes standalone files for manual integration. Qoder IDE/Desktop accepts custom stdio connections in its MCP settings; the current Qoder desktop client also stores user-level custom MCP entries in `%USERPROFILE%\.qoder\settings.json`. Back up and merge the generated object under `mcpServers`, preserving other entries, or use Qoder's MCP settings UI. The Qoder CLI also supports user, project, and local MCP scopes. See [the Qoder handoff](qoder-uga-handoff.md) for the tested launcher, approvals and image fallback. Other hosts can merge `mcpServers.json` under their existing `mcpServers` key.

## Cold-start check

The targeted test suite performs fresh subprocess stdio launches from unrelated working directories. It exercises both the generic 2024-11-05 launcher and the Qoder launcher, negotiates the Qoder 2025-11-25 protocol, lists tools, and makes a read-only `inspect_follow_guide` call that returns the MCP image block plus a local path fallback:

```powershell
.\.venv\Scripts\python.exe -B -m unittest tests.test_uga_mcp_setup -v
```

The probe sends no game-control calls and has no model integration. EOF closes the server cleanly. To manually inspect tool discovery, use Qoder's MCP settings or run the generated command in an MCP host and inspect its tools list. The server includes game-control tools for hosts that deliberately invoke them; this setup procedure does not start a game session or operate a game.

## Shared local knowledge search

The MCP server and director expose `uga_kb_search` for guides, mechanics and pitfalls. The Lumine2 movement controller retrieves a short reference once per unrestricted delegation and includes it in each action request when space permits; restricted walking legs prioritize their explicit local goal and hard limits. Both use the same local index. See [model access](model-knowledge-access.md) for examples and evidence rules, [the DS handoff](ds-uga-handoff.md) for bounded walking examples and return fields, and [the Qoder handoff](qoder-uga-handoff.md) for the Qoder test sequence.

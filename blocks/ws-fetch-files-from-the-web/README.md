# Fetch files from the web

Downloads files from URLs (one per line, or a base URL and file names) onto its output, for a project's assets or another block.

Base URL + Files: each name is fetched from the base URL (a GitHub raw folder, say). Or leave Base URL empty and give full URLs, one per line. Keep the output in a project folder (the node's keep) to put the files in the assets.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-fetch-files-from-the-web` · version 1 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker |

## Outputs

| Port | Type | Description |
|---|---|---|
| `files` Files | Files | The fetched files |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `base` Base URL | text | `""` | A folder on the web; the names in Files are added to it |
| `files` Files | textarea | `""` | One per line: a name (with Base URL) or a full URL |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.

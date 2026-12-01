# ── EsaSim block ──────────────────────────────────────────────────────
# Fetch files from the web (ws-fetch-files-from-the-web) · version 1 · worker block, Python: def run(ctx)
# Downloads files from URLs (one per line, or a base URL and file names) onto its output, for a project's assets or another block.
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-11-30
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   (none)
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   files       Files                     Files · The fetched files
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   base        text      Base URL = ""
#   files       textarea  Files = ""
# Runs on  Any worker. Return a dict to fill the "result" output.
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

def run(ctx):
    import os
    import urllib.request
    base = str(ctx.params.get("base") or "").strip()
    names = [l.strip() for l in str(ctx.params.get("files") or "").splitlines() if l.strip() and not l.strip().startswith("#")]
    if not names:
        raise RuntimeError("Files: name at least one file (with Base URL) or a full URL, one per line.")
    total, got = 0, []
    for i, n in enumerate(names):
        url = n if n.startswith("http") else base.rstrip("/") + "/" + n.lstrip("/")
        name = os.path.basename(n.split("?")[0])
        req = urllib.request.Request(url, headers={"User-Agent": "EsaSim worker"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        with open(ctx.output("files", name), "wb") as f:
            f.write(data)
        total += len(data)
        got.append(name)
        ctx.progress(100.0 * (i + 1) / len(names), name)
    ctx.log("Fetched %d files (%.1f MB)." % (len(got), total / 1e6))
    return {"files": len(got), "megabytes": round(total / 1e6, 2)}

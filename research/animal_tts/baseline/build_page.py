"""Build the listening page for a scored generation run.

Usage: build_page.py <run_dir> <eval_dir> <page_stem> <title>
Writes <page_stem>.html and <page_stem>-audio/ under the listening server
root. Audio is converted from float to 16-bit PCM at unity gain. Refuses to
overwrite.
"""
import html
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path.home() / ".cache/agent-work/zonos3-listen"
run, ev, stem, title = sys.argv[1:]
run, ev = Path(run), Path(ev)
audio_dir = ROOT / f"{stem}-audio"
audio_dir.mkdir(exist_ok=False)
items = json.load(open(ev / "items.json"))
items = items if isinstance(items, list) else items.get("items") or items["takes"]
rows = []
for it in items:
    x, sr = sf.read(run / f"{it['id']}.wav", dtype="float32")
    assert np.abs(x).max() < 1.0, it["id"]
    sf.write(audio_dir / f"{it['id']}.wav", x, sr, subtype="PCM_16")
    w = it["words"]
    rows.append(
        f"<tr><td>{html.escape(it['kind'])}<br><small>{html.escape(it['id'])}</small></td>"
        f"<td>{html.escape(it['text'])}<br><small>ASR heard: {html.escape(it['hypothesis_raw'])}</small><br>"
        f"<audio controls preload=none src='{stem}-audio/{it['id']}.wav'></audio></td>"
        f"<td><small>S{w['sub']} D{w['del']} I{w['ins']} / {w['ref']}</small></td></tr>"
    )
page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;color:#222;background:#fafaf8;max-width:1000px;margin:40px auto;padding:0 24px}}h1{{font-size:28px}}p,small{{color:#666}}td{{border-top:1px solid #ddd;padding:10px 8px;vertical-align:top}}audio{{width:100%}}table{{border-collapse:collapse;width:100%}}</style>
<h1>{html.escape(title)}</h1>
<p>Unmodified OmniVoice, one generation per row, unity gain. The ASR line is a machine transcript, not a listening result. S/D/I are word substitutions, deletions and insertions against the text without its tag.</p>
<table>{''.join(rows)}</table></html>
"""
with open(ROOT / f"{stem}.html", "x") as f:
    f.write(page)
print(len(rows), "rows")

#!/usr/bin/env python3
"""Pass/fail listening page for call-infill-v1 (CPU only).

  .venv/bin/python research/animal_tts/infill/build_page.py

Takes are converted from float to 16-bit PCM at unity gain. Each take has the
base model's plain take of the same sentence and the planted call's codec copy
under a fold. Refuses to overwrite anything.
"""

import hashlib
import html
import json
import shutil
import sys
from pathlib import Path

import soundfile as sf

EXPERIMENT = "call-infill-v1"
OUT = Path("/home/gianpaj/datasets/zonos3-animals/omnivoice-v1") / EXPERIMENT
LISTEN = Path("/home/gianpaj/.cache/agent-work/zonos3-listen")
ASSETS_NAME = "omnivoice-call-infill-audio"
ASSETS = LISTEN / ASSETS_NAME
PAGE = LISTEN / "omnivoice-call-infill.html"
BUILD = OUT / "page-build.json"
PLAIN = "omnivoice-baseline-audition-audio"
CALLS = "omnivoice-codec-passfail-audio"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


for p in (ASSETS, PAGE, BUILD):
    if p.exists():
        sys.exit(f"refusing to overwrite existing output: {p}")

rows = [json.loads(line) for line in (OUT / "results.jsonl").read_text().splitlines()]
ASSETS.mkdir()
e = html.escape
STYLE = ('body{font:16px/1.5 system-ui,sans-serif;color:#222;background:#fafaf8;max-width:1000px;margin:40px auto;padding:0 24px}'
         'h1{font-size:28px}h2{font-size:20px}p,small,summary{color:#666}section{border-top:1px solid #ddd;padding:20px 0}'
         'audio{width:100%}label{margin-right:24px}textarea{width:100%;font:inherit}'
         '@media(max-width:600px){body{margin:24px auto;padding:0 16px}}')
p = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
     '<title>Speech around a call</title><style>' + STYLE + '</style>',
     '<h1>Does this sound like one performance?</h1>',
     '<p>Diagnostic. The call in each take is one of the approved calls, planted. '
     'The model generated the speech before and after it in the same pass.</p>']
records = []
for r in rows:
    x, sr = sf.read(OUT / r["wav"], dtype="float32")
    assert abs(x).max() < 1.0
    sf.write(ASSETS / r["wav"], x, sr, subtype="PCM_16")
    plain, call = f"{r['baseline_plain_id']}.wav", f"{r['call']}-codec.wav"
    assert (LISTEN / PLAIN / plain).exists() and (LISTEN / CALLS / call).exists()
    records.append({"id": r["id"], "file": r["wav"], "sha256": sha(ASSETS / r["wav"]),
                    "source_samples_sha256": r["samples_sha256"]})
    p.append(f'<section data-item="{e(r["id"])}"><h3>{e(r["id"])}</h3><p>{e(r["text"])}</p>'
             f'<audio controls preload="none" src="{ASSETS_NAME}/{e(r["wav"])}"></audio>'
             f'<p><label><input type="radio" name="{e(r["id"])}" value="pass"> Pass</label>'
             f'<label><input type="radio" name="{e(r["id"])}" value="fail"> Fail</label></p>'
             '<p><textarea rows="2" placeholder="Notes"></textarea></p>'
             f'<details><summary>Same sentence without a call, and the call alone</summary>'
             f'<audio controls preload="none" src="{PLAIN}/{e(plain)}"></audio>'
             f'<audio controls preload="none" src="{CALLS}/{e(call)}"></audio></details></section>')

p.append('<section><button id="copy">Copy verdicts</button> <small id="msg"></small>'
         '<p><textarea id="dump" rows="4" readonly hidden></textarea></p></section>')
p.append("""<script>
const K='%s';let st={};try{st=JSON.parse(localStorage.getItem(K)||'{}')}catch(_){}
const save=()=>{try{localStorage.setItem(K,JSON.stringify(st))}catch(_){}};
document.querySelectorAll('section[data-item]').forEach(s=>{const id=s.dataset.item,v=st[id]=st[id]||{};
s.querySelectorAll('input[type=radio]').forEach(r=>{r.checked=v.verdict===r.value;r.addEventListener('change',()=>{v.verdict=r.value;save()})});
const t=s.querySelector('textarea');t.value=v.note||'';t.addEventListener('input',()=>{v.note=t.value;save()})});
document.getElementById('copy').onclick=async()=>{const t=JSON.stringify({experiment:K,verdicts:st},null,1);const d=document.getElementById('dump');d.value=t;d.hidden=false;try{await navigator.clipboard.writeText(t);document.getElementById('msg').textContent='Copied'}catch(_){document.getElementById('msg').textContent='Copy the text below'}};
document.addEventListener('play',e=>{if(e.target.tagName==='AUDIO')document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()})},true);
</script></html>""" % EXPERIMENT)
page = "".join(p)
assert "/home/" not in page
with open(PAGE, "x") as f:
    f.write(page)
with open(BUILD, "x") as f:
    f.write(json.dumps({"id": EXPERIMENT, "script_sha256": sha(__file__), "page_sha256": sha(PAGE),
                        "items": records}, indent=1) + "\n")
print("page", sha(PAGE), "items", len(records))

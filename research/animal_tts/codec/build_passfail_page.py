#!/usr/bin/env python3
"""Pass/fail listening page for the Higgs copies in higgs-codec-v1 (CPU only).

  .venv/bin/python research/animal_tts/codec/build_passfail_page.py

One clip per item: the Higgs copy at the source's loudness, with the source
under a fold for use after a fail. The clips are the level-matched listening
copies build_page.py wrote, copied under names that say what they are.
Refuses to overwrite anything.
"""

import hashlib
import html
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENT = "higgs-codec-passfail-v1"
OUT = Path("/home/gianpaj/datasets/zonos3-animals/omnivoice-v1/higgs-codec-v1")
LISTEN = Path("/home/gianpaj/.cache/agent-work/zonos3-listen")
BLIND_ASSETS = LISTEN / "omnivoice-higgs-codec-audio"
ASSETS_NAME = "omnivoice-codec-passfail-audio"
ASSETS = LISTEN / ASSETS_NAME
PAGE = LISTEN / "omnivoice-codec-passfail.html"
BUILD = OUT / "listening" / "passfail-v1.build.json"
GROUPS = [
    ("Complete performances", "Judge the whole take: the voice, the call and the joins between them.",
     lambda it: it["id"].startswith("perf-") and not it.get("non_lion")),
    ("Calls", "", lambda it: it["role"] == "approved-isolated-call"),
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


for p in (ASSETS, PAGE, BUILD):
    if p.exists():
        sys.exit(f"refusing to overwrite existing output: {p}")

protocol = json.load(open(HERE / "protocol.json"))
built = {b["item"]: b["letters"] for b in json.load(open(OUT / "build.json"))["items"]}


def copy(record, name):
    src = BLIND_ASSETS / record["file"]
    assert sha(src) == record["sha256"], src
    shutil.copyfile(src, ASSETS / name)
    return {"file": name, "sha256": record["sha256"]}


ASSETS.mkdir()
e = html.escape
STYLE = ('body{font:16px/1.5 system-ui,sans-serif;color:#222;background:#fafaf8;max-width:1000px;margin:40px auto;padding:0 24px}'
         'h1{font-size:28px}h2{font-size:20px}p,small,summary{color:#666}section{border-top:1px solid #ddd;padding:20px 0}'
         'audio{width:100%}label{margin-right:24px}textarea{width:100%;font:inherit}'
         '@media(max-width:600px){body{margin:24px auto;padding:0 16px}}')
p = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
     '<title>Codec pass or fail</title><style>' + STYLE + '</style>',
     '<h1>Good enough for the lion to sound like this?</h1>',
     '<p>Every clip is the codec copy, the best the model could learn to produce. '
     'Open the original only after a fail.</p>']
records = []
for title, hint, wanted in GROUPS:
    p.append(f'<h2>{e(title)}</h2>' + (f'<p>{e(hint)}</p>' if hint else ''))
    for it in filter(wanted, protocol["items"]):
        iid = it["id"]
        letters = built[iid]
        codec = copy(next(r for k, r in letters.items() if k != "ref" and r["arm"] == "higgs"), f"{iid}-codec.wav")
        original = copy(letters["ref"], f"{iid}-original.wav")
        records.append({"item": iid, "codec": codec, "original": original})
        p.append(f'<section data-item="{e(iid)}"><h3>{e(iid)}</h3>'
                 + (f'<p>{e(it["spoken_text"])}</p>' if it.get("spoken_text") else '')
                 + f'<audio controls preload="none" src="{ASSETS_NAME}/{e(codec["file"])}"></audio>'
                 + f'<p><label><input type="radio" name="{e(iid)}" value="pass"> Pass</label>'
                 + f'<label><input type="radio" name="{e(iid)}" value="fail"> Fail</label></p>'
                 + '<p><textarea rows="2" placeholder="Notes"></textarea></p>'
                 + f'<details><summary>Original</summary><audio controls preload="none" src="{ASSETS_NAME}/{e(original["file"])}"></audio></details>'
                 + '</section>')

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

#!/usr/bin/env python3
"""Blinded listening copies, results JSON and page for higgs-codec-v1 (CPU only).

  .venv/bin/python research/animal_tts/codec/build_page.py <protocol_sha256> <run_json_sha256>

The page and its served results JSON never contain the letter -> arm key;
that stays in the dataset's blind-map.json. Refuses to overwrite anything.
"""

import hashlib
import html
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from omnivoice.utils.audio import load_audio  # noqa: E402

EXPERIMENT = "higgs-codec-v1"
DATA = Path("/home/gianpaj/datasets/zonos3-animals")
OUT = DATA / "omnivoice-v1" / EXPERIMENT
LISTEN = Path("/home/gianpaj/.cache/agent-work/zonos3-listen")
ASSETS_NAME = "omnivoice-higgs-codec-audio"
ASSETS = LISTEN / ASSETS_NAME
PAGE = LISTEN / "omnivoice-higgs-codec.html"
SERVED = LISTEN / "omnivoice-higgs-codec-results.json"
BUILD = OUT / "build.json"
SR = 24_000
CLIP = 0.999
FALLBACK_GAIN_DB = -6.0


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


for p in (ASSETS, PAGE, SERVED, BUILD):
    if p.exists():
        sys.exit(f"refusing to overwrite existing output: {p}")

protocol_path = HERE / "protocol.json"
assert sha(protocol_path) == sys.argv[1], "protocol.json changed"
assert sha(OUT / "run.json") == sys.argv[2], "run.json changed"
protocol = json.load(open(protocol_path))
run = json.load(open(OUT / "run.json"))
blind = json.load(open(OUT / "blind-map.json"))
assert sha(OUT / "blind-map.json") == protocol["blinding"]["blind_map_sha256"] == run["blind_map_sha256"]
assert all(run["token_determinism_two_passes"].values())
outs = {o["item"]: o for o in run["outputs"]}

ASSETS.mkdir()
served_items, build_items = [], []
for it in protocol["items"]:
    iid = it["id"]
    o = outs[iid]
    src_path = DATA / it["source_path"]
    assert sha(src_path) == it["source_sha256"]
    src, rate = sf.read(src_path, dtype="float64")
    subtype = sf.info(str(src_path)).subtype
    x24 = load_audio(str(src_path), SR)[0].astype(np.float64)
    raw_r, _ = sf.read(OUT / o["arms"]["resample24k"]["file"], dtype="float64")
    assert np.array_equal(raw_r, x24.astype(np.float32).astype(np.float64)), iid
    assert sha(OUT / o["arms"]["higgs"]["file"]) == o["arms"]["higgs"]["sha256"]
    y, _ = sf.read(OUT / o["arms"]["higgs"]["file"], dtype="float64")
    denorm = 1.0 / o["normalisation_gain"]
    play = {"source": src, "resample24k": x24, "higgs": y[: x24.size] * denorm}
    rates = {"source": rate, "resample24k": SR, "higgs": SR}
    gain_db = 0.0
    if max(np.abs(v).max() for v in play.values()) >= CLIP:
        gain_db = FALLBACK_GAIN_DB
    gain = 10 ** (gain_db / 20)
    peaks = {a: float(np.abs(v).max() * gain) for a, v in play.items()}
    assert max(peaks.values()) < CLIP, (iid, peaks)

    files, letter_records = {}, {}
    ref = ASSETS / f"{iid}-ref.wav"
    for letter, arm in sorted(blind[iid].items()) + [("ref", "source")]:
        dst = ASSETS / f"{iid}-{letter}.wav"
        sig = play[arm] * gain
        if arm == "source" and gain_db == 0.0:
            shutil.copyfile(src_path, dst)
        else:
            sf.write(dst, sig, rates[arm], subtype=subtype)
        back, back_rate = sf.read(dst, dtype="float64")
        assert back_rate == rates[arm] and back.size == sig.size
        q = float(np.abs(back - sig).max())
        lsb = 1 / 32768 if subtype == "PCM_16" else 1 / 8388608
        assert q <= lsb + 1e-9, (iid, letter, q)
        letter_records[letter] = {"arm": arm, "file": dst.name, "sha256": sha(dst), "sample_rate": back_rate,
                                  "subtype": subtype, "samples": int(back.size), "peak": float(np.abs(back).max()),
                                  "clipped_at_full_scale": int((np.abs(back) >= 1.0).sum()),
                                  "max_quantisation_error": q}
        if letter != "ref":
            files[letter] = dst.name
    assert letter_records["ref"]["sha256"] == next(r["sha256"] for k, r in letter_records.items()
                                                   if k != "ref" and r["arm"] == "source")
    build_items.append({"item": iid, "playback_gain_db": gain_db, "higgs_denormalisation_gain": denorm,
                        "higgs_denormalisation_gain_db": 20 * np.log10(denorm), "letters": letter_records})

    m = run["metrics"][iid]
    pub = {k: it.get(k) for k in ("id", "role", "tag", "non_lion", "approval", "provenance", "license",
                                  "spoken_text", "selection", "channel_handling", "rating_dims")}
    pub.update({
        "source": {k: it["source"][k] for k in ("sample_rate", "channels", "seconds", "subtype")},
        "source_sha256": it["source_sha256"],
        "excerpt": it.get("excerpt"),
        "reference_file": ref.name, "letter_files": files, "playback_gain_db": gain_db,
        "codes_shape": o["codes_shape"], "codes_sha256": o["codes_sha256"],
        "normalisation_gain_db": o["normalisation_gain_db"],
        "descriptive_metrics_by_arm": m["arms"],
        "higgs_cut_tail_samples": m["higgs_cut_tail"]["samples"],
    })
    served_items.append(pub)

build = {"id": EXPERIMENT, "protocol_sha256": sys.argv[1], "run_sha256": sys.argv[2],
         "blind_map_sha256": sha(OUT / "blind-map.json"), "script_sha256": sha(__file__),
         "rules": protocol["levels"], "items": build_items}
with open(BUILD, "x") as f:
    f.write(json.dumps(build, indent=1) + "\n")

served = {
    "id": EXPERIMENT,
    "status": "Reconstructions complete. Nobody has listened yet; no quality is accepted.",
    "human_result": None,
    "protocol_sha256": sys.argv[1], "run_sha256": sys.argv[2],
    "blind_map_sha256": build["blind_map_sha256"],
    "blinding": "Letters A-C per item hide source, resample24k and higgs; the key is not in this file or the page.",
    "codec": protocol["codec"], "encode": protocol["encode"], "decode": protocol["decode"],
    "arms": protocol["arms"], "levels": protocol["levels"], "metrics_note": run["metrics_note"],
    "env": {k: run["env"][k] for k in ("commit", "torch", "transformers", "device", "models",
                                       "tokenizer_copies_identical")},
    "token_determinism_two_passes": run["token_determinism_two_passes"],
    "limits": [
        "One CPU pass per item (repeated once for determinism); GPU agreement not yet checked.",
        "Six approved isolated calls; their results do not approve any complete performance.",
        "Continuous takes and the cat passage are UNAPPROVED diagnostics; the cat passage is not a lion.",
        "Signal metrics are descriptive, not perceptual evidence.",
    ],
    "items": served_items,
}
blob = json.dumps(served, indent=1, ensure_ascii=False) + "\n"
assert "/home/" not in blob
with open(SERVED, "x") as f:
    f.write(blob)

# ---------------------------------------------------------------------------
# page (same minimal look as lion-general-codecs.html)
# ---------------------------------------------------------------------------
e = html.escape
STYLE = ('body{font:16px/1.5 system-ui,sans-serif;color:#222;background:#fafaf8;max-width:1000px;margin:40px auto;padding:0 24px}'
         'h1{font-size:28px}h2{font-size:20px}p,small{color:#666}section{border-top:1px solid #ddd;padding:20px 0}'
         'audio{width:100%}table{border-collapse:collapse;width:100%}td,th{padding:6px 8px;text-align:left;vertical-align:middle;border-bottom:1px solid #eee}'
         'input[type=number]{width:4.5em}textarea{width:100%;font:inherit}@media(max-width:600px){body{margin:24px auto;padding:0 16px}td,th{padding:4px}}')
ROLE = {"approved-isolated-call": "Approved isolated call",
        "speech-control": "Speech control",
        "unapproved-diagnostic": "UNAPPROVED diagnostic"}


def role_label(it):
    s = ROLE[it["role"]]
    if it.get("non_lion"):
        s += " · NON-LION (cat), non-commercial source"
    return s


def src_ref(it):
    return f'<audio controls preload="none" src="{ASSETS_NAME}/{e(it["reference_file"])}"></audio>'


p = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
     '<title>Higgs codec ceiling</title><style>' + STYLE + '</style>',
     '<p><a href="lion-general-codecs.html">General codec comparison</a></p>',
     '<h1>Higgs codec ceiling</h1>',
     '<p>Judged: the Higgs 24 kHz reconstruction, the codec OmniVoice trains on. Each item has three letters in a hidden order: '
     'the source, the source resampled to 24 kHz without the codec, and the Higgs round trip.</p>',
     '<p>Isolated-call results do not approve a complete performance.</p>']

p.append('<h2>A · Source references</h2><table><tr><th>Item</th><th>Status</th><th></th></tr>')
for it in served_items:
    p.append(f'<tr><td>{e(it["id"])}</td><td><small>{e(role_label(it))}</small></td><td>{src_ref(it)}</td></tr>')
p.append('</table>')

p.append('<h2>B · Blind comparison</h2><p>Rate each letter from 0 to 100 against the reference. '
         'Ratings stay in this browser until you copy them.</p>')
for it in served_items:
    dims = it["rating_dims"]
    p.append(f'<section data-item="{e(it["id"])}"><h3>{e(it["id"])}</h3><p>{e(role_label(it))}'
             + (f' · {e(it["spoken_text"])}' if it.get("spoken_text") else '')
             + (f' · all letters {it["playback_gain_db"]:+.0f} dB' if it["playback_gain_db"] else '') + '</p>')
    p.append(f'<p>Reference</p>{src_ref(it)}')
    p.append('<table><tr><th>Letter</th><th></th>' + ''.join(f'<th>{d}</th>' for d in dims) + '</tr>')
    for letter, fname in sorted(it["letter_files"].items()):
        p.append(f'<tr><td>{letter}</td><td><audio controls preload="none" src="{ASSETS_NAME}/{e(fname)}"></audio></td>'
                 + ''.join(f'<td><input type="number" min="0" max="100" data-k="{letter}.{d}"></td>' for d in dims) + '</tr>')
    p.append('</table><p><textarea rows="2" data-k="notes" placeholder="Notes"></textarea></p></section>')

p.append('<section><button id="copy">Copy ratings</button> <small id="msg"></small><p><textarea id="dump" rows="4" readonly hidden></textarea></p>'
         '<details><summary>Settings and provenance</summary><p><a href="omnivoice-higgs-codec-results.json">omnivoice-higgs-codec-results.json</a> '
         'lists settings, hashes and descriptive metrics. It does not reveal the letters.</p></details></section>')
p.append("""<script>
const K='higgs-codec-v1-ratings';let st={};try{st=JSON.parse(localStorage.getItem(K)||'{}')}catch(_){}
document.querySelectorAll('section[data-item]').forEach(s=>{const id=s.dataset.item;s.querySelectorAll('[data-k]').forEach(el=>{const k=id+'.'+el.dataset.k;if(st[k]!=null)el.value=st[k];el.addEventListener('input',()=>{st[k]=el.value;try{localStorage.setItem(K,JSON.stringify(st))}catch(_){}})})});
document.getElementById('copy').onclick=async()=>{const t=JSON.stringify({experiment:'higgs-codec-v1',ratings:st},null,1);const d=document.getElementById('dump');d.value=t;d.hidden=false;try{await navigator.clipboard.writeText(t);document.getElementById('msg').textContent='Copied'}catch(_){document.getElementById('msg').textContent='Copy the text below'}};
document.addEventListener('play',e=>{if(e.target.tagName==='AUDIO')document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()})},true);
</script></html>""")
page = "".join(p)
assert "/home/" not in page
with open(PAGE, "x") as f:
    f.write(page)
print("page", sha(PAGE), "served", sha(SERVED), "build", sha(BUILD), "assets", len(list(ASSETS.iterdir())))

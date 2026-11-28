"""Self-contained HTML gallery: per task, seed 0 sim views (left/right/wrist) + FLUX variants + ground truth."""
import base64, io, json, sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent  # heldout/: reads out/, synth/, packs/


def b64(path, w=420):
    im = Image.open(path).convert("RGB")
    im = im.resize((w, int(im.height * w / im.width)))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=72)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def short(prompt):
    return prompt.split(".")[0]


cards = []
for pack in ("mock_a", "mock_b", "mock_c"):
    out, syn = ROOT / "out" / pack, ROOT / "synth" / pack
    index = [json.loads(l) for l in open(syn / "index.jsonl")] if (syn / "index.jsonl").exists() else []
    for lab in sorted(out.glob("*_s0.json")):
        gt = json.loads(lab.read_text())
        tid = gt["task"]
        task_file = next((ROOT / "packs" / pack).glob(f"*_{tid}.json"), None)
        desc = json.loads(task_file.read_text())["description"] if task_file else "Public task, mock eval profile."
        sims = "".join(f'<figure><img src="{b64(out / f"{tid}_s0_{v}.jpg")}"><figcaption>sim · {v}</figcaption></figure>' for v in ("left", "right", "wrist"))
        fl = [r for r in index if r["source"].startswith(f"{tid}_s0_")][:4]
        flux = "".join(f'<figure><img src="{b64(syn / r["image"])}"><figcaption>FLUX · {r["view"]} · {short(r["prompt"])}</figcaption></figure>' for r in fl)
        bodies = "".join(f"<tr><td>{k}</td><td>{', '.join(f'{x:.3f}' for x in v['pos'])}</td><td>{'yes' if v['on_table'] else 'parked'}</td></tr>"
                         for k, v in gt["bodies"].items() if v["on_table"])
        cards.append(f"""<section><h2>{tid} <small>({pack}, seed 0, room {gt['room']})</small></h2>
<p><b>Instruction:</b> {gt['instruction']}<br><b>What it tests:</b> {desc}</p>
<div class=row>{sims}</div><div class=row>{flux or '<i>no FLUX variants yet</i>'}</div>
<details><summary>Ground-truth label (world xyz, metres)</summary><table><tr><th>body</th><th>pos</th><th>on table</th></tr>{bodies}</table></details></section>""")

html = f"""<!doctype html><meta charset=utf-8><title>Reality Check held-out tasks + FLUX synthetic data</title>
<style>body{{font:14px system-ui;margin:24px;background:#111;color:#eee}}section{{border-top:1px solid #333;padding:12px 0}}
.row{{display:flex;flex-wrap:wrap;gap:8px}}figure{{margin:0}}img{{width:420px;border-radius:4px}}figcaption{{font-size:12px;color:#aaa;max-width:420px}}
table{{border-collapse:collapse}}td,th{{border:1px solid #444;padding:2px 6px;font-size:12px}}small{{color:#888;font-weight:normal}}</style>
<h1>Held-out mock tasks + FLUX synthetic data</h1>
<p>Top row: simulator render under the mock <code>eval</code> profile (exact labels). Bottom row: FLUX.2 [klein] 4B edits of the same frame.
Check FLUX frames before trusting labels: it sometimes recolours the fixture or adds objects.</p>
{''.join(cards)}"""
(ROOT / "gallery.html").write_text(html)
print("cards", len(cards), "bytes", len(html))

import gradio as gr
import pandas as pd
import numpy as np
import joblib
import torch
import glob
import os
import json
import base64
from model import GraphCRISPR3D_V42, build_graph_v42

device = torch.device("cpu")
CKPT_DIR, DATA_DIR, FEAT_DIR, FIG_DIR = "checkpoints", "data", "features", "assets/figures"
VIDEO_PATH = "assets/video/crispr_mechanism.mp4"

df = pd.read_csv(f"{DATA_DIR}/v4_2_training.csv", low_memory=False)
CELL_MAP = {'HEK293 cells':0,'HeLa cells':1,'K562 cells':2,'T cells':3,'CD34+ cells':4}
cell_ids = df['Source'].map(CELL_MAP).fillna(0).astype(int).values

dna_g = np.load(f"{FEAT_DIR}/dnabert_guide_embeddings.npy")
dna_t = np.load(f"{FEAT_DIR}/dnabert_target_embeddings.npy")
epi   = np.load(f"{FEAT_DIR}/epigenetic_features_7dim.npy")
hic   = np.load(f"{FEAT_DIR}/hic_features_4dim.npy")
therm = np.load(f"{FEAT_DIR}/thermodynamic_features_10dim.npy")
ctx   = np.load(f"{FEAT_DIR}/genome_context_features.npy")

hic_adaptive = np.zeros_like(hic)
for cid, dims in [(1,[0,1,2,3]),(2,[0,3]),(0,[]),(3,[3]),(4,[3])]:
    mask = cell_ids == cid
    for d in dims: hic_adaptive[mask,d] = hic[mask,d]
hic = hic_adaptive

HIC_MASK_BY_CELL = {1:[1,1,1,1],2:[1,0,0,1],0:[0,0,0,1],3:[0,0,0,1],4:[0,0,0,1]}
hic_masks = np.zeros((len(df),4), dtype=np.float32)
for cid, dims in HIC_MASK_BY_CELL.items():
    hic_masks[cell_ids == cid] = dims

sc_epi=joblib.load(f"{CKPT_DIR}/scaler_epi.pkl"); sc_hic=joblib.load(f"{CKPT_DIR}/scaler_hic.pkl")
sc_therm=joblib.load(f"{CKPT_DIR}/scaler_therm.pkl"); sc_mm=joblib.load(f"{CKPT_DIR}/scaler_mm.pkl")
dna_g_mean=np.load(f"{CKPT_DIR}/dna_g_mean.npy"); dna_g_std=np.load(f"{CKPT_DIR}/dna_g_std.npy")
dna_t_mean=np.load(f"{CKPT_DIR}/dna_t_mean.npy"); dna_t_std=np.load(f"{CKPT_DIR}/dna_t_std.npy")

epi_n=sc_epi.transform(epi).astype(np.float32)
hic_n=sc_hic.transform(hic).astype(np.float32)
therm_n=sc_therm.transform(therm).astype(np.float32)
dna_g_n=((dna_g-dna_g_mean)/(dna_g_std+1e-8)).astype(np.float32)
dna_t_n=((dna_t-dna_t_mean)/(dna_t_std+1e-8)).astype(np.float32)
ctx_n=ctx.astype(np.float32)

BASES={'A':0,'C':1,'G':2,'T':3,'U':3}
def encode_mm(g,t,ml=23):
    enc=np.zeros(16,dtype=np.float32); g,t=str(g).upper(),str(t).upper()
    for i in range(min(len(g),len(t),ml)):
        gb,tb=BASES.get(g[i],-1),BASES.get(t[i],-1)
        if gb>=0 and tb>=0 and gb!=tb: enc[gb*4+tb]+=1
    return enc

model = GraphCRISPR3D_V42().to(device)
ckpt = torch.load(f"{CKPT_DIR}/V42_80_20_split_best.pt", map_location=device, weights_only=False)
model.load_state_dict(ckpt['model_state']); model.eval()
AUROC, AUPRC = ckpt.get('auroc',0), ckpt.get('auprc',0)
TOTAL_PARAMS = sum(p.numel() for p in model.parameters())

CELL_AVG = {}
for cid in range(5):
    m_neg = (cell_ids == cid) & (df['label'].fillna(0).values == 0)
    m_all = cell_ids == cid
    m = m_neg if m_neg.sum() >= 20 else m_all
    if m.sum() == 0: continue
    CELL_AVG[cid] = dict(
        epi=epi_n[m].mean(axis=0), hic=hic_n[m].mean(axis=0),
        therm=therm_n[m].mean(axis=0), ctx=ctx_n[m].mean(axis=0),
        dna_g=dna_g_n[m].mean(axis=0), dna_t=dna_t_n[m].mean(axis=0),
    )

def run_model(epi_v, therm_v, mm_v, hic_v, cell_id, dna_g_v, dna_t_v, ctx_v, mask_v, label=0):
    data = build_graph_v42(epi_v, therm_v, mm_v, hic_v, label, cell_id,
                            dna_g_v, dna_t_v, ctx_v, mask_v).to(device)
    data.batch = torch.zeros(data.x_epi.shape[0], dtype=torch.long)
    with torch.no_grad():
        return torch.sigmoid(model(data)).item()

def mini_dna_svg(height=260):
    n = int(height/22)
    parts = []
    for i in range(n):
        y = i*22+8
        x1 = 12+8*np.sin(i*0.6)
        x2 = 32-8*np.sin(i*0.6)
        parts.append(f'<line x1="{x1:.0f}" y1="{y}" x2="{x2:.0f}" y2="{y}" stroke="#2a3a45" stroke-width="1.2"/>')
        parts.append(f'<circle class="bp" style="animation-delay:{i*0.15}s" cx="{x1:.0f}" cy="{y}" r="3.2" fill="#7ee0b8"/>')
        parts.append(f'<circle class="bp" style="animation-delay:{i*0.15+0.4}s" cx="{x2:.0f}" cy="{y}" r="3.2" fill="#6fa8dc"/>')
    return f'<svg class="mini-dna" viewBox="0 0 44 {height}" xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'

def result_html(source, guide_seq, prob, feat_summary=None, note=""):
    pct = prob*100
    color = "#f0654f" if prob>=0.5 else "#31c48d"
    bg = "rgba(240,101,79,0.08)" if prob>=0.5 else "rgba(49,196,141,0.08)"
    verdict = "Likely off-target" if prob>=0.5 else "Likely not off-target"

    bars = ""
    if feat_summary:
        colors = {"Thermodynamic":"#f0a94f","Epigenomic":"#c894e8","Hi-C (3D contact)":"#6fa8dc","Mismatch signal":"#f0654f"}
        for label, val in feat_summary.items():
            w = min(100, val*100)
            c = colors.get(label, "#7ee0b8")
            bars += f"""<div class='feat-bar-row'>
                <div class='feat-bar-label'>{label}</div>
                <div class='feat-bar-track'><div class='feat-bar-fill' style='width:{w:.0f}%;background:{c};'></div></div>
            </div>"""

    return f"""
    <div class='result-wrap fade-in'>
      {mini_dna_svg()}
      <div style='font-family:Inter,sans-serif;padding:20px 24px;background:{bg};border:1px solid {color}33;border-radius:14px;min-height:260px;'>
        <div style='font-size:12px;color:#8b95a1;letter-spacing:0.8px;text-transform:uppercase;font-weight:600;'>{source}</div>
        <div style='font-size:15px;color:#d8dee6;margin:6px 0 16px;font-family:monospace;letter-spacing:1px;'>{guide_seq}</div>
        <div style='display:flex;align-items:baseline;gap:12px;'>
          <div style='font-size:52px;font-weight:800;color:{color};line-height:1;'>{pct:.1f}%</div>
          <div style='font-size:16px;font-weight:600;color:{color};'>{verdict}</div>
        </div>
        <div style='background:#232833;border-radius:8px;height:12px;width:100%;margin-top:18px;overflow:hidden;'>
          <div style='background:{color};height:100%;width:{pct:.1f}%;transition:width .4s;'></div>
        </div>
        {f"<div style='margin-top:22px;'><div style='color:#8b95a1;font-size:11px;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:10px;'>Input signal strength</div>{bars}</div>" if bars else ""}
        {f"<div style='color:#d9a441;font-size:12px;margin-top:18px;line-height:1.5;'>{note}</div>" if note else ""}
      </div>
    </div>"""

def result_placeholder():
    return """
    <div class='result-wrap'>
      <div style='background:#141821;border:1px dashed #2a2f3a;border-radius:14px;padding:28px 24px;min-height:260px;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center;'>
        <div style='display:flex;gap:6px;margin-bottom:18px;flex-wrap:wrap;justify-content:center;'>
          <span style='background:#16324a;color:#8fc4ef;padding:6px 12px;border-radius:8px;font-size:12px;font-weight:600;'>Guide + target</span>
          <span style='color:#4a9eff;'>&rarr;</span>
          <span style='background:#12402f;color:#93e8c3;padding:6px 12px;border-radius:8px;font-size:12px;font-weight:600;'>Graph</span>
          <span style='color:#4a9eff;'>&rarr;</span>
          <span style='background:#47341a;color:#f7c37c;padding:6px 12px;border-radius:8px;font-size:12px;font-weight:600;'>SAGE + GAT</span>
          <span style='color:#4a9eff;'>&rarr;</span>
          <span style='background:#123d2c;color:#6fe6ae;padding:6px 12px;border-radius:8px;font-size:12px;font-weight:600;'>Prediction</span>
        </div>
        <div style='color:#8b95a1;font-size:13px;max-width:320px;line-height:1.6;'>Your result will appear here, with a live signal-strength breakdown across thermodynamic, epigenomic, and 3D chromatin features.</div>
      </div>
    </div>"""

def cell_legend():
    cells = [
        ("HEK293", "#6fa8dc", "29,069 sites &middot; 103 guides &middot; most represented"),
        ("HeLa", "#7ee0b8", "4,218 sites &middot; 22 guides"),
        ("K562", "#f0a94f", "16,316 sites &middot; 20 guides"),
        ("T cells", "#c894e8", "686 sites &middot; 8 guides"),
        ("CD34+ HSPCs", "#f0654f", "244 sites &middot; 9 guides &middot; clinical relevance"),
    ]
    cards = "".join(f"""<div style='background:#141821;border:1px solid #232935;border-radius:12px;padding:14px 16px;flex:1;min-width:150px;'>
        <div style='color:{c};font-weight:700;font-size:13px;'>{name}</div>
        <div style='color:#8b95a1;font-size:11px;margin-top:6px;line-height:1.5;'>{desc}</div>
    </div>""" for name, c, desc in cells)
    return f"<div style='display:flex;gap:10px;flex-wrap:wrap;margin-top:24px;'>{cards}</div>"

def predict_dataset(selection):
    if not selection: return result_placeholder()
    idx = int(selection.split(":")[0]); row = df.iloc[idx]
    mm_raw = encode_mm(row['Guide_sequence'], row['Target_sequence'])
    mm_n = sc_mm.transform(mm_raw.reshape(1,-1))[0].astype(np.float32)
    prob = run_model(epi_n[idx], therm_n[idx], mm_n, hic_n[idx], cell_ids[idx],
                      dna_g_n[idx], dna_t_n[idx], ctx_n[idx], hic_masks[idx], row.get('label',0))
    feat_summary = {
        "Thermodynamic": float(np.clip(np.abs(therm_n[idx]).mean()/2, 0, 1)),
        "Epigenomic": float(np.clip(np.abs(epi_n[idx]).mean()/2, 0, 1)),
        "Hi-C (3D contact)": float(np.clip(np.abs(hic_n[idx]).mean()/2, 0, 1)),
        "Mismatch signal": float(np.clip(mm_raw.sum()/5, 0, 1)),
    }
    return result_html(row['Source'], row['Guide_sequence'], prob, feat_summary)

def predict_custom(guide_seq, target_seq, cell_name):
    guide_seq = (guide_seq or "").strip().upper()
    target_seq = (target_seq or guide_seq).strip().upper()
    if not guide_seq or any(c not in "ACGTU" for c in guide_seq):
        return "<div style='color:#f0654f;padding:20px;'>Enter a valid guide sequence (A/C/G/T only).</div>"
    cid = CELL_MAP[cell_name]
    avg = CELL_AVG[cid]
    mm_raw = encode_mm(guide_seq, target_seq)
    mm_n = sc_mm.transform(mm_raw.reshape(1,-1))[0].astype(np.float32)
    prob = run_model(avg['epi'], avg['therm'], mm_n, avg['hic'], cid,
                      avg['dna_g'], avg['dna_t'], avg['ctx'],
                      np.array(HIC_MASK_BY_CELL[cid], dtype=np.float32))
    feat_summary = {
        "Thermodynamic": float(np.clip(np.abs(avg['therm']).mean()/2, 0, 1)),
        "Epigenomic": float(np.clip(np.abs(avg['epi']).mean()/2, 0, 1)),
        "Hi-C (3D contact)": float(np.clip(np.abs(avg['hic']).mean()/2, 0, 1)),
        "Mismatch signal": float(np.clip(mm_raw.sum()/5, 0, 1)),
    }
    note = ("Sequence and mismatch pattern are yours, computed live. Chromatin, epigenomic, "
            "and thermodynamic context use this cell line's typical non-off-target profile "
            "as a baseline — a real genomic locus would need exact coordinates for exact values.")
    return result_html(cell_name, guide_seq, prob, feat_summary, note)

TOP_GUIDES_CACHE = "assets/top_guides_cache.csv"
def compute_top_guides(sample_per_cell=400):
    if os.path.exists(TOP_GUIDES_CACHE):
        return pd.read_csv(TOP_GUIDES_CACHE)

    sampled_idx = []
    for cid in range(5):
        idxs = np.where(cell_ids == cid)[0]
        if len(idxs) == 0:
            continue
        n = min(sample_per_cell, len(idxs))
        sampled_idx.extend(np.random.RandomState(42).choice(idxs, n, replace=False))

    rows = []
    for i in sampled_idx:
        row = df.iloc[i]
        mm_n = sc_mm.transform(encode_mm(row['Guide_sequence'], row['Target_sequence']).reshape(1,-1))[0].astype(np.float32)
        prob = run_model(epi_n[i], therm_n[i], mm_n, hic_n[i], cell_ids[i],
                          dna_g_n[i], dna_t_n[i], ctx_n[i], hic_masks[i], row.get('label',0))
        tl = row.get('label', 0)
        rows.append({"guide": row['Guide_sequence'], "cell": row['Source'], "true_label": tl,
                     "prob": prob, "correct": int(round(prob))==int(tl), "confidence": abs(prob-0.5)*2})
    out = pd.DataFrame(rows)
    os.makedirs("assets", exist_ok=True)
    out.to_csv(TOP_GUIDES_CACHE, index=False)
    return out

def top_guides_table():
    tg = compute_top_guides()
    tg = tg[tg['correct']].sort_values('confidence', ascending=False)
    parts = []
    for cell in CELL_MAP:
        sub = tg[tg['cell']==cell].drop_duplicates(subset='guide').head(5)
        if sub.empty: continue
        rows_html = "".join(
            f"<tr><td style='padding:8px 12px;font-family:monospace;color:#d8dee6;'>{r.guide}</td>"
            f"<td style='padding:8px 12px;color:#8b95a1;'>{'off-target' if r.true_label==1 else 'not off-target'}</td>"
            f"<td style='padding:8px 12px;color:#31c48d;font-weight:600;'>{r.prob*100:.1f}%</td></tr>"
            for r in sub.itertuples())
        parts.append(f"""
        <div style='margin-bottom:22px;'>
          <div style='font-weight:600;color:#eef1f5;margin-bottom:8px;font-size:14px;'>{cell}</div>
          <table style='width:100%;border-collapse:collapse;background:#161a22;border-radius:10px;overflow:hidden;border:1px solid #262b36;'>
            <tr style='color:#8b95a1;font-size:11px;text-align:left;text-transform:uppercase;letter-spacing:0.5px;'>
              <td style='padding:8px 12px;'>Guide sequence</td><td style='padding:8px 12px;'>True label</td><td style='padding:8px 12px;'>Confidence</td>
            </tr>{rows_html}
          </table></div>""")
    return "<div>" + "".join(parts) + "</div>"

fig_paths = sorted(glob.glob(f"{FIG_DIR}/*.png") + glob.glob(f"{FIG_DIR}/*.jpg"))

guide_options = []
for cell_name, cid in CELL_MAP.items():
    idxs = np.where(cell_ids == cid)[0][:60]
    for i in idxs:
        guide_options.append(f"{i}: {df.iloc[i]['Guide_sequence']}  (cell: {df.iloc[i]['Source']})")

# ---------------------------------------------------------------------------
# CSS — the dark theme below still powers every tab EXCEPT Home. Home is
# scoped to its own elem_id (#home-tab) so it can run a separate, light
# "dashboard" look without touching the rest of the app.
# ---------------------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
.gradio-container {background: #0b0e14 !important; font-family: 'Inter', sans-serif !important;}
#hero {background: linear-gradient(135deg, #0f2847 0%, #123d34 55%, #1a2e1f 100%);
       border-radius: 20px; padding: 44px 44px; margin-bottom: 22px; position: relative; overflow: hidden; border: 1px solid #1e2a3a;}
#hero h1 {font-size: 38px; font-weight: 800; color: #fff; margin: 10px 0; letter-spacing: -0.5px;}
#hero p {color: #b8c4d4; font-size: 15.5px; max-width: 580px; line-height: 1.6; position: relative; z-index: 2;}
.badge {display:inline-block; background:rgba(126,224,184,0.15); color:#7ee0b8; padding:6px 16px;
        border-radius:20px; font-size:12px; font-weight:700; letter-spacing:0.3px; position:relative; z-index:2; border:1px solid rgba(126,224,184,0.25);}
.stat-card {background:#141821; border:1px solid #232935; border-radius:14px; padding:20px 22px; transition: border-color .2s;}
.stat-card:hover {border-color:#3a4a5c;}
.stat-num {font-size:30px; font-weight:800;}
.stat-label {color:#8b95a1; font-size:13px; margin-top:6px; font-weight:500;}
.dna-wrap {position:absolute; right:10px; top:-10px; bottom:-10px; width:170px; z-index:1;}
@keyframes basepulse {0%,100%{opacity:.25} 50%{opacity:1}}
.bp {animation: basepulse 2.8s ease-in-out infinite;}
@keyframes snip {0%,80%,100%{transform:rotate(0deg)} 90%{transform:rotate(-18deg)}}
.scissors {animation: snip 2.2s ease-in-out infinite; transform-origin: 50px 50px;}
#pipe-row {flex-wrap: wrap; gap: 6px; align-items: center; justify-content: center; padding: 20px 0 28px;}
@media (max-width: 700px) {
  #pipe-row {flex-direction: column; align-items: stretch;}
  #pipe-row .connector {width: 3px !important; height: 22px !important; margin: 0 auto;}
}
.connector {width: 34px; height: 3px; border-radius: 2px; flex-shrink: 0; align-self: center;
            background-image: repeating-linear-gradient(90deg, #4a9eff 0 7px, transparent 7px 14px);
            background-size: 28px 100%; animation: flow 0.7s linear infinite;}
@keyframes flow {from{background-position-x:0} to{background-position-x:-28px}}
button.pipe-btn {min-width: 168px !important; border-radius: 12px !important; font-weight: 700 !important;
                  border-width: 1.5px !important; padding: 14px 18px !important; font-size: 14px !important;
                  transition: transform .15s, box-shadow .15s !important;}
button.pipe-btn:hover {transform: translateY(-2px) !important;}
button.pipe-guide {background: linear-gradient(160deg,#183a56,#122a3f) !important; color: #8fc4ef !important; border-color: #6fa8dc88 !important;}
button.pipe-guide:hover {box-shadow: 0 4px 18px rgba(111,168,220,0.35) !important;}
button.pipe-graph {background: linear-gradient(160deg,#12402f,#0d2e22) !important; color: #93e8c3 !important; border-color: #7ee0b888 !important;}
button.pipe-graph:hover {box-shadow: 0 4px 18px rgba(126,224,184,0.35) !important;}
button.pipe-sage {background: linear-gradient(160deg,#47341a,#33260f) !important; color: #f7c37c !important; border-color: #f0a94f88 !important;}
button.pipe-sage:hover {box-shadow: 0 4px 18px rgba(240,169,79,0.35) !important;}
button.pipe-gat {background: linear-gradient(160deg,#47341a,#33260f) !important; color: #f7c37c !important; border-color: #f0a94f88 !important;}
button.pipe-gat:hover {box-shadow: 0 4px 18px rgba(240,169,79,0.35) !important;}
button.pipe-fuse {background: linear-gradient(160deg,#372448,#271934) !important; color: #d9adf0 !important; border-color: #c894e888 !important;}
button.pipe-fuse:hover {box-shadow: 0 4px 18px rgba(200,148,232,0.35) !important;}
button.pipe-out {background: linear-gradient(160deg,#123d2c,#0b291e) !important; color: #6fe6ae !important; border-color: #31c48d88 !important;}
button.pipe-out:hover {box-shadow: 0 4px 18px rgba(49,196,141,0.35) !important;}
.result-wrap {position: relative; padding-right: 60px;}
.mini-dna {position: absolute; right: 0; top: 0; bottom: 0; width: 50px;}
.feat-bar-row {display: flex; align-items: center; gap: 8px; margin-top: 8px;}
.feat-bar-label {width: 130px; font-size: 12px; color: #8b95a1; flex-shrink: 0;}
.feat-bar-track {flex: 1; background: #232833; border-radius: 6px; height: 8px; overflow: hidden;}
.feat-bar-fill {height: 100%; border-radius: 6px; transition: width .4s;}

/* ============================================================
   HOME TAB — dark theme (matches the rest of the app), scoped
   to #home-tab so its rules don't leak into other tabs.
   ============================================================ */
#home-tab {background: transparent !important; border-radius: 0 !important; padding: 0 !important;}
#home-tab .home-hero {background: linear-gradient(135deg, #0f2847 0%, #123d34 55%, #1a2e1f 100%);
       border-radius: 18px; padding: 40px 40px 34px; margin-bottom: 20px; position: relative; overflow: hidden; border: 1px solid #1e2a3a;}
#home-tab .home-badge {display:inline-block; background:rgba(126,224,184,0.15); color:#7ee0b8; padding:5px 14px;
        border-radius:20px; font-size:11.5px; font-weight:700; letter-spacing:0.3px; position:relative; z-index:2; border:1px solid rgba(126,224,184,0.25);}
#home-tab .home-hero h1 {font-size: 32px; font-weight: 800; color: #fff; margin: 12px 0 4px; letter-spacing: -0.5px; position:relative; z-index:2;}
#home-tab .home-hero h2 {font-size: 16px; font-weight: 500; color: #c7d6e8; margin: 0 0 14px; position:relative; z-index:2;}
#home-tab .home-hero p {color: #a9b7c8; font-size: 14px; max-width: 610px; line-height: 1.65; margin: 0; position:relative; z-index:2;}
#home-tab .home-hero p b {color: #dfe8f1;}
#home-btn-row {gap: 12px !important; margin-top: 4px !important; margin-bottom: 22px !important;}
#home-btn-row button {border-radius: 10px !important; font-weight: 700 !important; font-size: 14px !important;
                        padding: 11px 20px !important; border-width: 1.5px !important; max-width: 190px !important;}
.home-btn-primary {background: #1ea672 !important; color: #fff !important; border-color: #1ea672 !important;}
.home-btn-primary:hover {background: #189060 !important;}
.home-btn-secondary {background: #16324a !important; color: #dfe8f1 !important; border-color: #2a4a68 !important;}
.home-btn-secondary:hover {background: #1c3f5c !important;}
.home-stat-card {background:#141821; border:1px solid #232935; border-radius:14px; padding:18px 20px; position:relative; transition: border-color .2s;}
.home-stat-card:hover {border-color:#3a4a5c;}
.home-stat-icon {position:absolute; top:16px; right:16px; width:30px; height:30px; border-radius:8px;
                  display:flex; align-items:center; justify-content:center; font-size:14px;}
.home-stat-num {font-size:26px; font-weight:800; line-height:1;}
.home-stat-label {color:#8b95a1; font-size:12.5px; margin-top:8px; font-weight:500;}
.home-highlight {background:#141821; border:1px solid #232935; border-left:4px solid; border-radius:12px;
                  padding:14px 16px; display:flex; align-items:center; gap:12px;}
.home-highlight-icon {width:32px; height:32px; border-radius:8px; display:flex; align-items:center;
                       justify-content:center; font-size:15px; flex-shrink:0;}
.home-highlight-title {font-weight:700; font-size:13.5px; color:#eef1f5;}
.home-highlight-sub {color:#8b95a1; font-size:11.5px; margin-top:2px;}
.home-section-label {color:#8b95a1; font-size:11.5px; font-weight:700; letter-spacing:0.8px;
                      text-transform:uppercase; margin: 24px 2px 10px;}
.home-why-card {background:#141821; border:1px solid #232935; border-radius:14px; padding:20px 20px 22px;}
.home-why-icon {width:34px; height:34px; border-radius:9px; display:flex; align-items:center;
                 justify-content:center; font-size:16px; margin-bottom:12px;}
.home-why-title {font-weight:700; font-size:14.5px; color:#eef1f5; margin-bottom:6px;}
.home-why-desc {color:#8b95a1; font-size:12.5px; line-height:1.6;}
#home-cta {background:#141821; border:1px solid #232935; border-radius:14px; padding:18px 22px;
            display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap; margin-top:22px;}
#home-cta .home-cta-title {font-weight:700; font-size:14.5px; color:#eef1f5;}
#home-cta .home-cta-sub {color:#8b95a1; font-size:12.5px; margin-top:3px;}
#home-cta-btn-row {flex-shrink:0 !important;}
#home-cta-btn-row button {background:#1ea672 !important; color:#fff !important; border-color:#1ea672 !important;
                            border-radius:10px !important; font-weight:700 !important; padding:11px 20px !important; max-width: 200px !important;}
#home-cta-btn-row button:hover {background:#189060 !important;}
.home-footer {text-align:center; color:#5a6472; font-size:11.5px; padding:20px 0 4px;}
.home-dna-wrap {position:absolute; right:14px; top:-6px; bottom:-6px; width:150px; z-index:1; opacity:0.9;}

/* ============================================================
   SHARED PAGE HEADER + CARD SYSTEM — used across every tab
   other than Home, so each page gets the same dashboard polish
   (section label, gradient title, animated entrance).
   ============================================================ */
@keyframes fadeInUp {from{opacity:0; transform:translateY(10px);} to{opacity:1; transform:translateY(0);}}
.fade-in {animation: fadeInUp .55s ease both;}
.page-header {position:relative; padding:26px 30px; margin-bottom:18px; border-radius:16px; overflow:hidden;
               background: linear-gradient(120deg, #0f2233 0%, #10241f 100%); border:1px solid #1e2a3a;}
.page-header .ph-label {color:#7ee0b8; font-size:11px; font-weight:700; letter-spacing:1px; text-transform:uppercase;}
.page-header h2 {color:#fff; font-size:24px; font-weight:800; margin:6px 0 6px; letter-spacing:-0.3px;}
.page-header p {color:#a9b7c8; font-size:13.5px; max-width:620px; line-height:1.6; margin:0;}
.page-header .ph-icon {position:absolute; right:22px; top:50%; transform:translateY(-50%); font-size:40px; opacity:0.5;}
.input-card {background:#12161f; border:1px solid #232935; border-radius:16px; padding:22px 22px 8px !important;}
.fig-card {background:#141821; border:1px solid #232935; border-radius:14px; padding:16px 18px; margin-bottom:14px;
           transition: border-color .2s, transform .2s;}
.fig-card:hover {border-color:#3a7a5c; transform:translateY(-2px);}
.fig-card .fc-tag {display:inline-block; background:rgba(126,224,184,0.12); color:#7ee0b8; font-size:10.5px;
                    font-weight:700; letter-spacing:0.5px; text-transform:uppercase; padding:3px 10px; border-radius:8px;}
.fig-card h4 {color:#eef1f5; font-size:14.5px; margin:8px 0 4px;}
.fig-card p {color:#8b95a1; font-size:12.5px; line-height:1.6; margin:0;}
.mech-card {display:flex; gap:12px; align-items:flex-start; background:#141821; border:1px solid #232935;
            border-radius:12px; padding:14px 16px; margin-bottom:10px;}
.mech-card .mc-num {flex-shrink:0; width:28px; height:28px; border-radius:50%; background:#123d2c; color:#6fe6ae;
                     font-weight:800; font-size:13px; display:flex; align-items:center; justify-content:center;}
.mech-card .mc-title {color:#eef1f5; font-weight:700; font-size:13.5px;}
.mech-card .mc-desc {color:#8b95a1; font-size:12px; margin-top:3px; line-height:1.55;}
.cas9-wrap {display:flex; justify-content:center; padding:6px 0 10px;}
@keyframes floaty {0%,100%{transform:translateY(0);} 50%{transform:translateY(-6px);}}
.floaty {animation: floaty 3.4s ease-in-out infinite;}
.about-card {background:#141821; border:1px solid #232935; border-radius:14px; padding:18px 20px;}
.about-card .ac-icon {width:32px; height:32px; border-radius:9px; display:flex; align-items:center;
                       justify-content:center; font-size:15px; margin-bottom:10px;}
.about-card h4 {color:#eef1f5; font-size:14px; margin:0 0 6px;}
.about-card p {color:#8b95a1; font-size:12.5px; line-height:1.6; margin:0;}
.pipeline-preview {display:flex; gap:6px; flex-wrap:wrap; align-items:center; justify-content:center;
                    padding:18px 0 6px;}
.pv-badge {background:#141821; border:1px solid #232935; color:#b8c4d4; font-size:11.5px; font-weight:600;
           padding:8px 14px; border-radius:9px; white-space:nowrap;}
.pv-arrow {color:#3a7a9c; font-size:14px;}

/* ============================================================
   INTERACTIVITY PASS — 3D DNA helix, particle fields, animated
   tagline ticker, draggable/shuffleable figure gallery, and
   livelier hover states on existing cards/buttons.
   ============================================================ */
.particle-field {position:absolute; inset:0; z-index:1; pointer-events:none; overflow:hidden;}
.particle {position:absolute; border-radius:50%; opacity:.55; animation-timing-function:ease-in-out; animation-iteration-count:infinite;
           background:radial-gradient(circle,#7ee0b8 0%,rgba(126,224,184,0) 70%);}
@keyframes floatp {0%,100%{transform:translateY(0) scale(1); opacity:.35;} 50%{transform:translateY(-14px) scale(1.15); opacity:.75;}}
.page-header .ph-label, .page-header h2, .page-header p {position:relative; z-index:2;}

.dna3d-scene {position:absolute; right:6px; top:0; bottom:0; width:170px; z-index:1; perspective:820px; pointer-events:none;}
.dna3d-helix {position:absolute; top:50%; left:50%; width:0; height:0; transform-style:preserve-3d; animation:spin3d 10s linear infinite;}
@keyframes spin3d {from{transform:translate(-50%,-50%) rotateY(0deg);} to{transform:translate(-50%,-50%) rotateY(360deg);}}
.dna3d-rung {position:absolute; top:0; left:0; width:0; height:0; transform-style:preserve-3d;}
.dna3d-bar {position:absolute; top:-1.5px; left:-46px; width:92px; height:3px; border-radius:2px; opacity:.85;
            background:linear-gradient(90deg,#7ee0b8,#6fa8dc);}
.dna3d-base {position:absolute; top:-7px; width:14px; height:14px; border-radius:50%; animation:basepulse 2.6s ease-in-out infinite;}
.dna3d-base-a {left:-53px; background:#7ee0b8; box-shadow:0 0 10px #7ee0b8;}
.dna3d-base-b {left:39px; background:#6fa8dc; box-shadow:0 0 10px #6fa8dc;}

.ticker-bar {display:flex; align-items:center; gap:10px; background:#141821; border:1px solid #232935; border-radius:12px;
             padding:12px 18px; margin-bottom:18px; color:#b8c4d4; font-size:13px; font-weight:600;}
.ticker-dot {width:8px; height:8px; border-radius:50%; background:#31c48d; box-shadow:0 0 8px #31c48d; flex-shrink:0;
             animation:basepulse 1.8s ease-in-out infinite;}
#ticker-text {transition: opacity .3s ease;}

.shuffle-grid {display:grid; grid-template-columns:repeat(auto-fill,minmax(230px,1fr)); gap:16px;}
.shuffle-card {background:#141821; border:1px solid #232935; border-radius:14px; padding:12px; cursor:grab;
               transition: transform .15s, border-color .15s, box-shadow .15s;}
.shuffle-card:active {cursor:grabbing;}
.shuffle-card.dragging {opacity:.35;}
.shuffle-card:hover {border-color:#3a7a5c; transform:translateY(-3px); box-shadow:0 8px 22px rgba(0,0,0,.35);}
.shuffle-card img {width:100%; border-radius:8px; display:block; margin-bottom:10px; pointer-events:none;}
.shuffle-controls {display:flex; gap:10px; align-items:center; margin-top:16px; flex-wrap:wrap;}
.shuffle-btn {background:#16324a; color:#dfe8f1; border:1.5px solid #2a4a68; border-radius:9px; padding:9px 16px;
              font-weight:700; font-size:12.5px; cursor:pointer; transition: background .15s, transform .15s;}
.shuffle-btn:hover {background:#1c3f5c; transform:translateY(-1px);}
.shuffle-hint {color:#5a6472; font-size:11.5px;}

.btn-glow:hover {box-shadow:0 0 16px rgba(49,196,141,.45) !important; transform:translateY(-1px);}
.home-stat-card:hover, .home-why-card:hover, .about-card:hover {transform:translateY(-3px); box-shadow:0 8px 22px rgba(0,0,0,.3);}
"""

def dna_helix_svg(height=300, width=170):
    n = int(height/22)
    parts = []
    for i in range(n):
        y = i*22+10
        x1 = 65+35*np.sin(i*0.55)
        x2 = 105-35*np.sin(i*0.55)
        parts.append(f'<line x1="{x1:.0f}" y1="{y}" x2="{x2:.0f}" y2="{y}" stroke="#2a3a45" stroke-width="1.5"/>')
        parts.append(f'<circle class="bp" style="animation-delay:{i*0.12}s" cx="{x1:.0f}" cy="{y}" r="5.5" fill="#7ee0b8"/>')
        parts.append(f'<circle class="bp" style="animation-delay:{i*0.12+0.4}s" cx="{x2:.0f}" cy="{y}" r="5.5" fill="#6fa8dc"/>')
    return f'<svg class="dna-wrap" viewBox="0 0 170 {height}" xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'

CAS9_SVG = """
<svg width="120" height="120" viewBox="0 0 120 120" style="margin:0 auto;display:block;">
  <ellipse cx="60" cy="55" rx="34" ry="30" fill="#1c2734" stroke="#f0a94f" stroke-width="1.5"/>
  <line x1="30" y1="55" x2="4" y2="55" stroke="#7ee0b8" stroke-width="2.5"/>
  <line x1="90" y1="55" x2="116" y2="55" stroke="#6fa8dc" stroke-width="2.5"/>
  <g class="scissors">
    <line x1="60" y1="55" x2="76" y2="30" stroke="#f0654f" stroke-width="3" stroke-linecap="round"/>
    <line x1="60" y1="55" x2="76" y2="80" stroke="#f0654f" stroke-width="3" stroke-linecap="round"/>
    <circle cx="60" cy="55" r="3" fill="#f0654f"/>
  </g>
  <text x="60" y="102" text-anchor="middle" font-size="11" fill="#8b95a1" font-family="Inter,sans-serif">Cas9 + sgRNA</text>
</svg>
"""

HERO = f"""
<div id="hero">
  {dna_helix_svg()}
  <span class="badge">MULTIMODAL GRAPH NEURAL NETWORK</span>
  <h1>GraphCRISPR-3D</h1>
  <p>Predicting CRISPR-Cas9 off-target sites by fusing DNA sequence, thermodynamics,
  epigenomics, and 3D chromatin structure (Hi-C) through GraphSAGE and GATv2 attention.</p>
</div>
"""

def stat(num, label, color):
    return f"""<div class="stat-card"><div class="stat-num" style="color:{color}">{num}</div>
    <div class="stat-label">{label}</div></div>"""

# ---------------------------------------------------------------------------
# INTERACTIVITY PASS — 3D DNA helix, particle fields, animated tagline
# ticker, and a draggable/shuffleable figure gallery. `js_on_load` is the
# Gradio-supported way to attach live JS to a gr.HTML block (raw <script>
# tags are inert once inserted via innerHTML) — `element` below refers to
# that component's root node.
# ---------------------------------------------------------------------------

def particles_html(n=9):
    """Deterministic floating glow dots, layered behind hero/page-header text."""
    spans = []
    for i in range(n):
        x = (i * 37) % 100
        y = (i * 53) % 100
        size = 4 + (i % 4) * 2
        delay = (i * 0.6) % 5
        dur = 5 + (i % 3)
        spans.append(f'<span class="particle" style="left:{x}%;top:{y}%;width:{size}px;height:{size}px;'
                     f'animation-name:floatp;animation-delay:{delay:.1f}s;animation-duration:{dur}s;"></span>')
    return f'<div class="particle-field">{"".join(spans)}</div>'

def dna3d_helix_html(n=16, height=280):
    """A genuinely 3D, continuously-rotating double helix (CSS 3D transforms, no JS)."""
    step_deg = (360 / (n - 1)) * 1.4
    rungs = []
    for i in range(n):
        y = -height / 2 + i * (height / (n - 1))
        angle = i * step_deg
        delay_a, delay_b = i * 0.11, i * 0.11 + 0.35
        rungs.append(f"""<div class="dna3d-rung" style="transform:translateY({y:.1f}px) rotateY({angle:.1f}deg);">
            <div class="dna3d-bar"></div>
            <div class="dna3d-base dna3d-base-a" style="animation-delay:{delay_a:.2f}s;"></div>
            <div class="dna3d-base dna3d-base-b" style="animation-delay:{delay_b:.2f}s;"></div>
        </div>""")
    return f'<div class="dna3d-scene"><div class="dna3d-helix">{"".join(rungs)}</div></div>'

TAGLINE_PHRASES = [
    "Fusing DNA sequence, epigenetics & 3D chromatin.",
    "GraphSAGE + GATv2 attention — Hi-C aware.",
    "Cross-cell generalization, strictly validated.",
    "Explainable, node-level attribution.",
]

def home_ticker_html():
    return f"""
    <div class="ticker-bar fade-in">
      <span class="ticker-dot"></span>
      <span id="ticker-text">{TAGLINE_PHRASES[0]}</span>
      <span class="ticker-phrases" data-phrases='{json.dumps(TAGLINE_PHRASES)}' style="display:none;"></span>
    </div>"""

TICKER_JS = """
const bar = element.querySelector('.ticker-bar');
if (bar && !bar.dataset.wired) {
  bar.dataset.wired = '1';
  const holder = element.querySelector('.ticker-phrases');
  const phrases = JSON.parse(holder.dataset.phrases);
  const textEl = element.querySelector('#ticker-text');
  let i = 0;
  setInterval(() => {
    i = (i + 1) % phrases.length;
    textEl.style.opacity = 0;
    setTimeout(() => { textEl.textContent = phrases[i]; textEl.style.opacity = 1; }, 300);
  }, 3200);
}
"""

def _b64_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")

def interactive_gallery_html(paths):
    cards = []
    for p in paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        tag, title, desc = FIG_INFO.get(stem, ("Figure", stem.replace("_", " "), ""))
        b64 = _b64_image(p)
        cards.append(f"""<div class="shuffle-card fade-in" draggable="true" data-stem="{stem}">
            <img src="data:image/png;base64,{b64}" alt="{title}" draggable="false"/>
            <span class="fc-tag">{tag}</span>
            <h4>{title}</h4>
            <p>{desc}</p>
        </div>""")
    grid = f'<div class="shuffle-grid">{"".join(cards)}</div>'
    controls = """
    <div class="shuffle-controls">
      <button type="button" class="shuffle-btn" data-action="shuffle">&#128256; Shuffle figures</button>
      <button type="button" class="shuffle-btn" data-action="reset">&#8634; Reset order</button>
      <span class="shuffle-hint">Tip: drag any card to reorder it manually.</span>
    </div>"""
    return grid + controls

GALLERY_JS = """
const grid = element.querySelector('.shuffle-grid');
if (grid && !grid.dataset.wired) {
  grid.dataset.wired = '1';
  const original = Array.from(grid.children);
  let dragSrc = null;
  original.forEach(card => {
    card.addEventListener('dragstart', () => { dragSrc = card; card.classList.add('dragging'); });
    card.addEventListener('dragend', () => card.classList.remove('dragging'));
    card.addEventListener('dragover', e => e.preventDefault());
    card.addEventListener('drop', e => {
      e.preventDefault();
      if (dragSrc && dragSrc !== card) {
        const cards = Array.from(grid.children);
        if (cards.indexOf(dragSrc) < cards.indexOf(card)) grid.insertBefore(dragSrc, card.nextSibling);
        else grid.insertBefore(dragSrc, card);
      }
    });
  });
  element.querySelectorAll('.shuffle-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      if (btn.dataset.action === 'shuffle') {
        const cards = Array.from(grid.children);
        for (let i = cards.length - 1; i > 0; i--) {
          const j = Math.floor(Math.random() * (i + 1));
          [cards[i], cards[j]] = [cards[j], cards[i]];
        }
        cards.forEach(c => grid.appendChild(c));
      } else {
        original.forEach(c => grid.appendChild(c));
      }
    });
  });
}
"""

STEP_INFO = {
    "guide": ("Guide + target", "The 20nt sgRNA sequence and its candidate genomic target site — the raw input, before any processing."),
    "graph": ("46-node graph", "Each position in the guide (23 slots) and target (23 slots) becomes a node. Nodes connect via base-pairing (guide to target), backbone (position to next position), and PAM-region edges."),
    "sage": ("GraphSAGE x2", "Each node updates itself by averaging information from its direct neighbors, twice — so information can travel two hops across the graph before the next stage."),
    "gat": ("GATv2 x2 (4 heads)", "Attention layers that learn which connections matter more than others. Real Hi-C contact-frequency data is fed in here as an edge weight, so positions that are physically close in 3D space get extra influence on the attention score."),
    "fuse": ("Pool + fuse w/ DNABERT", "The whole 46-node graph is averaged into one vector, then combined with a 768-dimensional DNABERT sequence embedding via cross-modal attention, merging structural and sequence understanding."),
    "out": ("Off-target probability", "A single linear layer turns the fused vector into one number: the model's estimated probability that this guide-target pair is a genuine off-target cleavage site."),
}
STEP_COLORS = {"guide":"#8fc4ef","graph":"#93e8c3","sage":"#f7c37c","gat":"#f7c37c","fuse":"#d9adf0","out":"#6fe6ae"}

def step_detail(key):
    title, body = STEP_INFO[key]
    color = STEP_COLORS[key]
    return f"""<div style='padding:18px 20px;background:#141821;border-radius:12px;border:1px solid {color}44;margin-bottom:16px;'>
    <b style='color:{color};font-size:16px;'>{title}</b>
    <p style='color:#b8c4d4;margin-top:10px;line-height:1.6;font-size:14px;'>{body}</p></div>"""

ABOUT_MD = f"""
### GraphCRISPR-3D

A graph neural network for predicting CRISPR-Cas9 off-target sites, integrating
DNA sequence, thermodynamics, epigenomics, and 3D chromatin structure (Hi-C).

**Held-out test performance** — AUROC `{AUROC:.4f}`, AUPRC `{AUPRC:.4f}`

**Architecture (as actually deployed in this checkpoint)**
- Node features: 7-D epigenomic + 10-D thermodynamic + 16-D mismatch encoding, concatenated
- 2x GraphSAGE layers (384 → 256 → 256)
- 2x GATv2 attention layers (4 heads, Hi-C contact frequency as edge weight)
- Global mean pooling → 256-D graph vector
- Fused with 768-D DNABERT-6 sequence embeddings via cross-modal transformer attention
- Single output head — off-target probability
- Cell-type embedding covering 5 lines (HEK293, HeLa, K562, T cells, CD34+)
- {TOTAL_PARAMS:,} trainable parameters

**Dataset** — 143 guides / 50,533 fine-tuning samples across 5 cell types (HEK293, HeLa, K562, T cells, CD34+ HSPCs)

**Data sources** — CIRCLE-seq, GUIDE-seq, and CHANGE-seq assays (Lazzarotto et al. 2020), harmonized to GRCh38/hg38.

**Note on scale** — this app's dropdowns browse a subset of the 50,533 fine-tuning
samples for responsiveness, sampled across all 5 cell lines. The model was also
pre-trained on a separate, larger pool of 295,773 cell-free samples before fine-tuning
on these 50,533 in-cell, cell-type-labeled sites — a two-stage cell-free-to-in-cell strategy.

*Note: earlier planning documents describe a different configuration (8-head attention,
64-D sequence embedding, dual-task output). The numbers above reflect what this
checkpoint and code actually run.*
"""

# ---------------------------------------------------------------------------
# NEW HOME PAGE — light dashboard layout (hero / stats / highlights / why / CTA)
# ---------------------------------------------------------------------------

def home_dna_helix_svg(height=210, width=150):
    """Blinking DNA helix for the Home hero — same pulse animation (.bp / basepulse)
    already defined in the global CSS, reused here at hero scale."""
    n = int(height/20)
    parts = []
    for i in range(n):
        y = i*20+10
        x1 = 55+30*np.sin(i*0.55)
        x2 = 95-30*np.sin(i*0.55)
        parts.append(f'<line x1="{x1:.0f}" y1="{y}" x2="{x2:.0f}" y2="{y}" stroke="#2a4a45" stroke-width="1.4"/>')
        parts.append(f'<circle class="bp" style="animation-delay:{i*0.13}s" cx="{x1:.0f}" cy="{y}" r="4.6" fill="#7ee0b8"/>')
        parts.append(f'<circle class="bp" style="animation-delay:{i*0.13+0.4}s" cx="{x2:.0f}" cy="{y}" r="4.6" fill="#6fa8dc"/>')
    return f'<svg class="home-dna-wrap" viewBox="0 0 150 {height}" xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'

def home_hero_html():
    return f"""
    <div class="home-hero">
      {particles_html()}
      {dna3d_helix_html()}
      <span class="home-badge">MULTIMODAL GRAPH NEURAL NETWORK</span>
      <h1>GraphCRISPR-3D</h1>
      <h2>Multimodal CRISPR Off-Target Prediction</h2>
      <p>The first deep-learning model integrating DNA sequence, epigenetics, Hi-C 3D chromatin
      contacts, thermodynamics, and a <b>16-dim mismatch type encoding</b> — fused through
      <b>multiple modality encoders</b> for accurate cross-cell CRISPR off-target prediction.</p>
    </div>
    """

def home_stat_card(num, label, color, icon_bg, icon):
    return f"""<div class="home-stat-card">
        <div class="home-stat-icon" style="background:{icon_bg};">{icon}</div>
        <div class="home-stat-num" style="color:{color};">{num}</div>
        <div class="home-stat-label">{label}</div>
    </div>"""

def home_highlight(border_color, icon_bg, icon, title, sub):
    return f"""<div class="home-highlight" style="border-left-color:{border_color};">
        <div class="home-highlight-icon" style="background:{icon_bg};">{icon}</div>
        <div>
          <div class="home-highlight-title">{title}</div>
          <div class="home-highlight-sub">{sub}</div>
        </div>
    </div>"""

def home_why_card(icon_bg, icon, title, desc):
    return f"""<div class="home-why-card">
        <div class="home-why-icon" style="background:{icon_bg};">{icon}</div>
        <div class="home-why-title">{title}</div>
        <div class="home-why-desc">{desc}</div>
    </div>"""

def home_stats_row_html():
    cards = [
        home_stat_card(f"{len(df):,}", "Validated Sites", "#2f6fed", "#e8f0fe", "🗄️"),
        home_stat_card("5", "Cell Lines Supported", "#1ea672", "#e5f7ee", "✨"),
        home_stat_card(f"{AUROC:.3f}", "Cross-sgRNA Test AUROC", "#e08a2c", "#fdf1e2", "🎯"),
        # NOTE: static claim — update this number if your baseline comparison table changes.
        home_stat_card("4", "Baseline Tools Outperformed", "#8b5cf6", "#f1ebfd", "🏆"),
    ]
    return f"""<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin-bottom:14px;">{''.join(cards)}</div>"""

def home_highlights_row_html():
    items = [
        home_highlight("#8b5cf6", "#f1ebfd", "🎭", "Guide masking 50%", "reduced overfit gap 0.258 → 0.055"),
        home_highlight("#1ea672", "#e5f7ee", "⚖️", "Focal + Dice loss", "+ WeightedRandomSampler"),
        home_highlight("#e08a2c", "#fdf1e2", "🧲", "GATv2 attention", "fixes static attention problem"),
    ]
    return f"""<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-bottom:8px;">{''.join(items)}</div>"""

def home_why_section_html():
    cards = [
        home_why_card("#e8f0fe", "🧩", "Multimodal Integration",
                       "Fuses DNA sequence, epigenetic signals, Hi-C 3D chromatin architecture, "
                       "and binding thermodynamics into one unified graph representation."),
        home_why_card("#e5f7ee", "🔲", "Cross-Cell Generalization",
                       "Train on known cell lines and predict accurately on completely unseen "
                       "cell types — validated with strict leave-one-cell-line-out evaluation."),
        home_why_card("#fdf1e2", "💡", "Explainable AI",
                       "Node-importance attribution pinpoints exactly which nucleotide positions "
                       "and graph edges drive each individual off-target prediction."),
    ]
    return f"""
    <div class="home-section-label">WHY GRAPHCRISPR-3D</div>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;">{''.join(cards)}</div>
    """

def home_cta_html():
    return """
    <div id="home-cta">
      <div>
        <div class="home-cta-title">Ready to assess a guide RNA?</div>
        <div class="home-cta-sub">Enter a 20–23 nt sgRNA, pick a cell line, and get a calibrated off-target risk profile in seconds.</div>
      </div>
    </div>
    """

def home_pipeline_preview_html():
    steps = ["Guide + target", "46-node graph", "GraphSAGE x2", "GATv2 x2", "Cross-modal fuse", "Off-target %"]
    badges = ""
    for i, s in enumerate(steps):
        badges += f"<span class='pv-badge'>{s}</span>"
        if i < len(steps) - 1:
            badges += "<span class='pv-arrow'>&#10230;</span>"
    return f"""
    <div class="home-section-label">THE PIPELINE, IN BRIEF</div>
    <div class="pipeline-preview">{badges}</div>
    <div style="text-align:center;color:#5a6472;font-size:11.5px;margin-top:6px;">Open the <b style="color:#8b95a1;">How it works</b> tab to step through each stage.</div>
    """

def page_header_html(label, title, subtitle, icon="&#129516;"):
    return f"""
    <div class="page-header fade-in">
      {particles_html(6)}
      <span class="ph-icon">{icon}</span>
      <div class="ph-label">{label}</div>
      <h2>{title}</h2>
      <p>{subtitle}</p>
    </div>
    """

FIG_INFO = {
    "Bootstrap_K562": ("Robustness", "Bootstrap validation — K562",
        "1,000 bootstrap resamples of the K562 test set, showing the AUROC/AUPRC confidence interval around the point estimate."),
    "Confusion_matrices": ("Evaluation", "Confusion matrices, all 5 cell lines",
        "Predicted vs. true off-target calls at the default 0.5 threshold, broken out per cell line."),
    "Interpretability_nodes": ("Explainability", "GNNExplainer node attribution",
        "Per-node importance scores from GNNExplainer, showing which guide/target positions the model actually leans on for a given prediction."),
    "Stage1_preprocessing": ("Pipeline — Stage 1", "Data preprocessing",
        "Raw CIRCLE-seq, GUIDE-seq, and CHANGE-seq reads harmonized into guide-target pairs on GRCh38/hg38."),
    "Stage2_features": ("Pipeline — Stage 2", "Multimodal feature extraction",
        "Thermodynamic, epigenomic, Hi-C 3D-contact, genome-context, and DNABERT sequence features computed per pair."),
    "Stage3_training_curves": ("Pipeline — Stage 3", "Training curves",
        "Loss and AUROC/AUPRC across training epochs for the cell-free pre-training and in-cell fine-tuning stages."),
    "Stage4_ablation": ("Pipeline — Stage 4", "Modality ablation",
        "Performance with each modality (sequence, epigenomic, thermodynamic, Hi-C) removed one at a time, isolating its contribution."),
    "Stage4b_hic_contribution": ("Pipeline — Stage 4b", "Hi-C contact contribution",
        "Effect of feeding real Hi-C contact frequency in as a GATv2 edge weight, vs. a uniform-weight ablation."),
    "Stage5_results": ("Pipeline — Stage 5", "Final held-out results",
        "Held-out test performance across all 5 cell lines for the deployed V4.2 checkpoint."),
    "TrueOT_validation": ("External check", "TrueOT benchmark validation",
        "Performance on the independent TrueOT benchmark dataset, outside the CIRCLE/GUIDE/CHANGE-seq training distribution."),
}

def fig_caption_html(stem):
    tag, title, desc = FIG_INFO.get(stem, ("Figure", stem.replace("_"," "), ""))
    return f"""
    <div class="fig-card fade-in">
      <span class="fc-tag">{tag}</span>
      <h4>{title}</h4>
      <p>{desc}</p>
    </div>
    """

def mech_steps_html():
    steps = [
        ("Recognition", "Cas9, loaded with a guide RNA, scans genomic DNA searching for a matching protospacer sequence."),
        ("PAM binding", "Cas9 first checks for a short PAM motif (NGG) immediately downstream — no PAM, no cut, regardless of sequence match."),
        ("R-loop formation", "If the PAM is present, the DNA unwinds and the guide RNA base-pairs with the target strand, displacing the other strand."),
        ("Cleavage", "The HNH and RuvC nuclease domains each cut one DNA strand, producing a blunt double-strand break ~3bp upstream of the PAM."),
        ("Repair (& off-targets)", "The cell repairs the break via NHEJ or HDR. The same process can occur at imperfectly matched sites — these off-target cuts are what this model predicts."),
    ]
    cards = "".join(f"""<div class='mech-card fade-in' style='animation-delay:{i*0.08}s'>
        <div class='mc-num'>{i+1}</div>
        <div><div class='mc-title'>{t}</div><div class='mc-desc'>{d}</div></div>
    </div>""" for i, (t, d) in enumerate(steps))
    return f"<div>{cards}</div>"

def about_cards_html():
    cards = [
        ("#e8f0fe", "&#128202;", "Dataset", f"{len(df):,} guide-target sites &middot; 143 guides &middot; 50,533 in-cell fine-tuning samples across 5 cell types, plus a 295,773-sample cell-free pre-training pool."),
        ("#e5f7ee", "&#129516;", "Architecture", f"2x GraphSAGE + 2x GATv2 (Hi-C-weighted edges) over a 46-node guide/target graph, cross-modal fused with 768-D DNABERT embeddings &middot; {TOTAL_PARAMS:,} parameters."),
        ("#fdf1e2", "&#128300;", "Data sources", "CIRCLE-seq, GUIDE-seq, and CHANGE-seq assays (Lazzarotto et al. 2020), harmonized to GRCh38/hg38, plus the independent TrueOT benchmark for external validation."),
    ]
    parts = "".join(f"""<div class='about-card fade-in'>
        <div class='ac-icon' style='background:{bg};'>{icon}</div>
        <h4>{title}</h4><p>{desc}</p>
    </div>""" for bg, icon, title, desc in cards)
    return f"<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;margin:18px 0 6px;'>{parts}</div>"

with gr.Blocks(css=CSS, title="GraphCRISPR-3D") as demo:
    with gr.Tabs() as tabs:
        with gr.Tab("Home", id=0, elem_id="home-tab"):
            gr.HTML(home_hero_html())
            gr.HTML(home_ticker_html(), js_on_load=TICKER_JS)
            with gr.Row(elem_id="home-btn-row"):
                start_btn = gr.Button("▶  Start Prediction", elem_classes=["home-btn-primary"])
                paper_btn = gr.Button("📄  About Us", elem_classes=["home-btn-secondary"])

            gr.HTML(home_stats_row_html())
            gr.HTML(home_highlights_row_html())
            gr.HTML(home_why_section_html())
            gr.HTML(home_pipeline_preview_html())
            gr.HTML(home_cta_html())
            with gr.Row(elem_id="home-cta-btn-row"):
                cta_btn = gr.Button("Run a Prediction")
            gr.HTML("<div class='home-footer'>GraphCRISPR-3D &middot; Final Year Research Project</div>")

        with gr.Tab("Predict your own guide", id=1):
            gr.HTML(page_header_html("LIVE PREDICTION", "Predict your own guide",
                     "Enter any 20–23nt guide sequence, choose a cell line, and the model runs a live forward pass — "
                     "sequence and mismatch signal are computed exactly; chromatin/epigenomic context uses that cell "
                     "line's typical baseline.", "&#129516;"))
            with gr.Row():
                with gr.Column(scale=1, elem_classes=["input-card"]):
                    gr.HTML(mini_dna_svg(height=70))
                    guide_in = gr.Textbox(label="Guide RNA sequence (20nt)", placeholder="e.g. GAGTCCGAGCAGAAGAAGAA")
                    target_in = gr.Textbox(label="Target DNA sequence (optional)", placeholder="leave blank for a perfect match")
                    cell_in = gr.Dropdown(choices=list(CELL_MAP.keys()), value="HEK293 cells", label="Cell line")
                    custom_btn = gr.Button("Predict", variant="primary", elem_classes=["btn-glow"])
                with gr.Column(scale=2):
                    custom_out = gr.HTML(value=result_placeholder())
            custom_btn.click(fn=predict_custom, inputs=[guide_in, target_in, cell_in], outputs=custom_out)
            gr.HTML(cell_legend())

        with gr.Tab("Browse dataset guides", id=2):
            gr.HTML(page_header_html("REAL TRAINING DATA", "Browse dataset guides",
                     "Pick any real guide-target pair from the 50,533-sample fine-tuning set and see exactly what "
                     "the model predicts for it, across all 5 cell lines.", "&#128218;"))
            with gr.Row():
                with gr.Column(scale=1, elem_classes=["input-card"]):
                    gr.HTML(mini_dna_svg(height=70))
                    dropdown = gr.Dropdown(choices=guide_options, label="Pick a guide-target pair (all 5 cell lines)")
                    btn = gr.Button("Predict", variant="primary", elem_classes=["btn-glow"])
                with gr.Column(scale=2):
                    out = gr.HTML(value=result_placeholder())
            btn.click(fn=predict_dataset, inputs=dropdown, outputs=out)
            gr.HTML(cell_legend())

        with gr.Tab("How it works", id=3):
            gr.HTML(page_header_html("MODEL INTERNALS", "How it works",
                     "Click any stage below to see what actually happens there — from raw guide/target sequence "
                     "to a graph, through GraphSAGE and GATv2 attention, to a single off-target probability.", "&#9881;&#65039;"))
            gr.HTML(f"<div class='cas9-wrap'><div class='floaty'>{CAS9_SVG}</div></div>")
            step_out = gr.HTML(value=step_detail("guide"))
            with gr.Row(elem_id="pipe-row"):
                keys = list(STEP_INFO.keys())
                for idx, key in enumerate(keys):
                    b = gr.Button(STEP_INFO[key][0], size="sm", elem_classes=["pipe-btn", f"pipe-{key}"])
                    b.click(fn=lambda k=key: step_detail(k), outputs=step_out)
                    if idx < len(keys)-1:
                        gr.HTML("<div class='connector'></div>")

        with gr.Tab("Model performance", id=4):
            gr.HTML(page_header_html("RESULTS", "Model performance",
                     "Held-out test metrics for the deployed V4.2 checkpoint, plus every evaluation and ablation "
                     "figure produced during development.", "&#128200;"))
            gr.HTML(f"""<div class='fade-in' style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:14px;margin-bottom:20px;">
                {stat(f"{AUROC:.4f}", "Held-out AUROC", "#31c48d")}
                {stat(f"{AUPRC:.4f}", "Held-out AUPRC", "#6fa8dc")}
                {stat(f"{TOTAL_PARAMS:,}", "Trainable parameters", "#f0a94f")}
                {stat(f"{len(df):,}", "Fine-tuning samples", "#c894e8")}
            </div>""")
            if fig_paths:
                gr.Gallery(value=fig_paths, columns=2, height=420)
                gr.Markdown("### Figure notes — drag to reorder, or shuffle")
                gr.HTML(interactive_gallery_html(fig_paths), js_on_load=GALLERY_JS)
            else:
                gr.Markdown("No figures found in `assets/figures/` yet.")

        with gr.Tab("Top performing guides", id=5):
            gr.HTML(page_header_html("HIGH CONFIDENCE", "Top performing guides",
                     "Highest-confidence correct predictions, per cell line, from a sample of the real training data.", "&#127942;"))
            load_btn = gr.Button("Load top guides", variant="primary")
            top_out = gr.HTML()
            load_btn.click(fn=top_guides_table, outputs=top_out)

        with gr.Tab("CRISPR mechanism", id=6):
            gr.HTML(page_header_html("BIOLOGY PRIMER", "CRISPR mechanism",
                     "How CRISPR-Cas9 finds, binds, and cuts its target — and why imperfect matches sometimes get cut too.", "&#129516;"))
            with gr.Row():
                with gr.Column(scale=3):
                    if os.path.exists(VIDEO_PATH):
                        gr.Video(value=VIDEO_PATH)
                    else:
                        gr.Markdown(f"Video not found — copy it to `{VIDEO_PATH}`.")
                with gr.Column(scale=2):
                    gr.HTML(f"<div class='cas9-wrap'><div class='floaty'>{CAS9_SVG}</div></div>")
                    gr.HTML(mech_steps_html())

        with gr.Tab("About", id=7):
            gr.HTML(HERO)
            gr.HTML(about_cards_html())
            gr.Markdown(ABOUT_MD)

    # Home tab wiring: "Start Prediction" and the bottom CTA both jump to the
    # custom-guide predictor; "View Paper" jumps to the About tab, which holds
    # the model/paper details — point it at a real PDF/link if you have one.
    start_btn.click(lambda: gr.Tabs(selected=1), outputs=tabs)
    cta_btn.click(lambda: gr.Tabs(selected=1), outputs=tabs)
    paper_btn.click(lambda: gr.Tabs(selected=7), outputs=tabs)

    gr.HTML("<div style='text-align:center;color:#5a6472;font-size:12px;padding:20px 0 4px;'>"
            "Data: CIRCLE-seq, GUIDE-seq, CHANGE-seq assays (Lazzarotto et al. 2020) &middot; "
            "143 guides, 50,533 fine-tuning samples across 5 cell lines</div>")

demo.launch(theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"))
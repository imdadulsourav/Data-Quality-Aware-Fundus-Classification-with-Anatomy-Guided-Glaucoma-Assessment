# == Stand-alone Grad-CAM figure from notebook A's v3_state.tar ==========================================
# Paste as ONE cell in any Kaggle notebook that has notebook A attached. It does NOT need the other
# cells of notebook C: it reads the frozen bundle, the manifest/split and the cached images straight
# from the tar, and writes the figure to OUT_DIR.
#
# Makes N_FIGS candidate figures (fig_gradcam_1.png ... fig_gradcam_5.png). Each has rows Glaucoma, Healthy,
# Myopia and columns: fundus | global-expert Grad-CAM | disc region | disc-specialist Grad-CAM.
# Cases  : TEST images the expert classifies correctly, ranked by confidence; candidate k uses the
#          QUANTILES[k] confidence quantile of each class (1 = median, then 25%, 75%, 10%, 90%).
import os, re, io, json, glob, tarfile, time
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F, timm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

# ---------------- settings ----------------
TAR_PATH     = "/kaggle/input/notebooks/istiakshawon/notebook-a/v3_state.tar"
WORK         = "/kaggle/working/gradcam_work"      # small extraction (bundle + needed images only)
OUT_DIR      = "/kaggle/working"                   # the figure lands here
SHOW_CLASSES = ["Glaucoma", "Healthy", "Myopia"]
CAM_EXPERT   = None                                # None = best validation accuracy among global experts
CMAP, ALPHA  = "turbo", 0.45
QUANTILES    = [0.50, 0.25, 0.75, 0.10, 0.90]       # one candidate figure per entry
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(WORK, exist_ok=True)

if not os.path.exists(TAR_PATH):                    # fall back to a search
    hits = glob.glob("/kaggle/input/**/v3_state.tar", recursive=True)
    assert hits, "v3_state.tar not found - attach notebook A's output"
    TAR_PATH = hits[0]
print("tar:", TAR_PATH)

def _norm(n): return re.sub(r"^\./", "", n)

def extract(wanted):
    """Extract only the tar members for which wanted(name) is True. Returns the set of names found."""
    found = set(); t0 = time.time()
    with tarfile.open(TAR_PATH, "r:") as tf:
        for m in tf:
            n = _norm(m.name)
            if m.isfile() and wanted(n):
                dst = Path(WORK) / n; dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(tf.extractfile(m).read()); found.add(n)
    print(f"  extracted {len(found)} files in {time.time()-t0:.0f}s")
    return found

# ---------------- 1. bundle.json, manifest, split ----------------
print("pass 1: bundle metadata")
extract(lambda n: n in ("fundus_v3/inference_bundle/bundle.json", "fundus_v3/inference_bundle/manifest.csv",
                        "fundus_v3/inference_bundle/split_indices.json", "fundus_v3/manifest.csv",
                        "fundus_v3/split_indices.json"))
BD = f"{WORK}/fundus_v3/inference_bundle"
bundle = json.load(open(f"{BD}/bundle.json"))
man_p = f"{BD}/manifest.csv" if os.path.exists(f"{BD}/manifest.csv") else f"{WORK}/fundus_v3/manifest.csv"
spl_p = f"{BD}/split_indices.json" if os.path.exists(f"{BD}/split_indices.json") else f"{WORK}/fundus_v3/split_indices.json"
man, split = pd.read_csv(man_p), json.load(open(spl_p))
SHORT, C_NUM = bundle["class_short"], len(bundle["classes"])
sp = bundle["specialist"]; TRI = sp["triangle_index"]
feat_names = sp["feat_names"]
need = ["key", "label", "gpath", "dpath", "cpath"] + feat_names
miss = [c for c in need if c not in man.columns]
assert not miss, f"manifest.csv lacks columns {miss}; has {list(man.columns)}"

if CAM_EXPERT is None:
    CAM_EXPERT = max((t for t, m in bundle["experts"].items() if m["view"] == "global"),
                     key=lambda t: bundle["experts"][t]["val_acc"])
em = bundle["experts"][CAM_EXPERT]
print("global expert:", CAM_EXPERT, em["resolved_backbone"], "| specialist:", sp["resolved_backbone"])

test = man[man["key"].isin(set(split["test"]))].reset_index(drop=True)
show_idx = {n: SHORT.index(n) for n in SHOW_CLASSES}
test = test[test["label"].isin(show_idx.values())].reset_index(drop=True)
print("test images in the shown classes:", test["label"].map(lambda i: SHORT[i]).value_counts().to_dict())

# ---------------- 2. weights + images of those test rows ----------------
def tar_name(p):                                     # '/kaggle/.../cache_v3/global/x.jpg' -> 'cache_v3/global/x.jpg'
    m = re.search(r"(cache_v3/.*)$", str(p)); assert m, p; return m.group(1)
want_img = {tar_name(p) for col in ("gpath", "dpath", "cpath") for p in test[col]}
want_w = {f"fundus_v3/inference_bundle/{em['weights_file']}", f"fundus_v3/inference_bundle/{sp['weights_file']}"}
print("pass 2: weights and cached images")
got = extract(lambda n: n in want_img or n in want_w)
assert want_w <= got, f"weights missing from tar: {want_w - got}"
for col in ("gpath", "dpath", "cpath"):
    test[col] = [f"{WORK}/{tar_name(p)}" for p in test[col]]
missing_img = [p for col in ("gpath", "dpath", "cpath") for p in test[col] if not os.path.exists(p)]
assert not missing_img, f"{len(missing_img)} cached images are not in the tar, e.g. {missing_img[:2]}"

# ---------------- 3. models ----------------
class Expert(nn.Module):                              # parameter names 'net.*' as in the training notebook
    def __init__(self, name, n):
        super().__init__(); self.net = timm.create_model(name, pretrained=False, num_classes=n)
    def forward(self, x): return self.net(x)

class AnatomySpecialist(nn.Module):                   # same layout as the training notebook
    def __init__(self, name, n_feats, n_cls=3, hidden=32):
        super().__init__()
        self.net = timm.create_model(name, pretrained=False, num_classes=0)
        self.fmlp = nn.Sequential(nn.Linear(n_feats, hidden), nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.head = nn.Linear(self.net.num_features + hidden, n_cls)
    def forward(self, x, f): return self.head(torch.cat([self.net(x), self.fmlp(f)], 1))

def load_sd(p):
    sd = torch.load(p, map_location=DEVICE); return sd.get("state_dict", sd) if isinstance(sd, dict) else sd

gm = Expert(em["resolved_backbone"], C_NUM).to(DEVICE)
r = gm.load_state_dict(load_sd(f"{WORK}/fundus_v3/inference_bundle/{em['weights_file']}"), strict=False)
print("expert  missing/unexpected keys:", len(r.missing_keys), len(r.unexpected_keys))
sm = AnatomySpecialist(sp["resolved_backbone"], len(feat_names), 3, sp["feat_hidden"]).to(DEVICE)
sm.load_state_dict(load_sd(f"{WORK}/fundus_v3/inference_bundle/{sp['weights_file']}"))
gm.eval(); sm.eval()

# ---------------- 4. preprocessing identical to training (Resize + ImageNet normalise) ----------------
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
def load(p): return np.array(Image.open(p).convert("RGB"))
def to_x(img, size):
    a = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    return torch.from_numpy(((a - MEAN) / STD).transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
fm, fs = np.array(sp["feat_mean"]), np.array(sp["feat_std"])
SEG_OK = feat_names.index("seg_ok")
def std_feats(raw):                                   # same as the notebook's std_feats
    raw = np.asarray(raw, float)[None]; Z = (raw - fm) / fs
    Z = np.where(np.isfinite(Z), Z, 0.0); Z[:, SEG_OK] = np.nan_to_num(raw[:, SEG_OK]); return Z.astype(np.float32)

# ---------------- 5. Grad-CAM ----------------
def _cam(f, score):
    g, = torch.autograd.grad(score, f)
    nchw = not (f.ndim == 4 and f.shape[3] > f.shape[1])
    cam = F.relu((g.mean((2, 3), keepdim=True) * f).sum(1))[0] if nchw else F.relu((g.mean((1, 2), keepdim=True) * f).sum(-1))[0]
    cam = cam.detach().float().cpu().numpy(); return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

def cam_global(x):
    with torch.enable_grad():
        f = gm.net.forward_features(x); lg = gm.net.forward_head(f)
        p = lg.softmax(1)[0].detach().cpu().numpy(); c = int(lg.argmax(1))
        return _cam(f, lg[0, c]), c, p

def cam_spec(x, feats):
    with torch.enable_grad():
        f = sm.net.forward_features(x); pooled = sm.net.forward_head(f)
        lg = sm.head(torch.cat([pooled, sm.fmlp(feats)], 1))
        p = lg.softmax(1)[0].detach().cpu().numpy(); c = int(lg.argmax(1))
        return _cam(f, lg[0, c]), c, p

def overlay(img, cam):
    c = cv2.resize(cam, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    c = cv2.GaussianBlur(c, (0, 0), sigmaX=max(img.shape[:2]) / 96); c = (c - c.min()) / (c.max() - c.min() + 1e-8)
    rgb = plt.get_cmap(CMAP)(c)[..., :3]; a = ALPHA * (img.mean(2) > 8)[..., None]
    return (img / 255.0 * (1 - a) + rgb * a).clip(0, 1)

# ---------------- 6. ranked correct cases per class ----------------
ranked = {}
for name, c9 in show_idx.items():
    cand = []
    for i in test.index[test["label"] == c9]:
        with torch.no_grad():
            p = gm(to_x(load(test.at[i, "gpath"]), em["img_size"])).softmax(1)[0].cpu().numpy()
        if int(p.argmax()) == c9: cand.append((float(p[c9]), i))
    cand.sort(); ranked[name] = cand
    print(f"{name}: {len(cand)} correctly classified test images")

# ---------------- 7. one figure per candidate ----------------
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 8, "pdf.fonttype": 42})
from IPython.display import display, Image as IPImage
log = []
for k, q in enumerate(QUANTILES, 1):
    cases = [(n, ranked[n][int(round(q * (len(ranked[n]) - 1)))][1]) for n in SHOW_CLASSES]
    fig, axes = plt.subplots(len(cases), 4, figsize=(6.6, 1.5 * len(cases) + 1.9))
    fig.subplots_adjust(left=0.08, right=0.995, top=0.90, bottom=0.12, wspace=0.04, hspace=0.30)
    heads = ["Fundus", f"Expert Grad-CAM\n({CAM_EXPERT.replace('_', '-')})", "Disc region", "Disc specialist\nGrad-CAM"]
    for j, h in enumerate(heads): axes[0, j].set_title(h, fontsize=7.8, fontweight="bold", pad=3, linespacing=1.15)
    for r, (name, i) in enumerate(cases):
        img_g, img_d = load(test.at[i, "gpath"]), load(test.at[i, "dpath"])
        cg, pg, prob_g = cam_global(to_x(img_g, em["img_size"]))
        xs = to_x(load(test.at[i, "cpath"]), sp["img_size"])
        fs_ = torch.from_numpy(std_feats(test.loc[i, feat_names].to_numpy(float))).to(DEVICE)
        cs, ps, prob_s = cam_spec(xs, fs_)
        axes[r, 0].imshow(img_g); axes[r, 1].imshow(overlay(img_g, cg))
        axes[r, 2].imshow(img_d); axes[r, 3].imshow(overlay(img_d, cs))
        axes[r, 0].set_ylabel(name, fontsize=9, fontweight="bold", labelpad=4)
        axes[r, 1].set_xlabel(f"Predicted {SHORT[pg]}\np = {prob_g[pg]:.2f}", fontsize=6.8, labelpad=2, linespacing=1.1)
        axes[r, 3].set_xlabel(f"Predicted {SHORT[TRI[ps]]}\np = {prob_s[ps]:.2f}", fontsize=6.8, labelpad=2, linespacing=1.1)
        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
        log.append({"figure": k, "quantile": q, "class": name, "key": test.at[i, "key"]})
    cax = fig.add_axes([0.28, 0.045, 0.44, 0.012])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1)), cax=cax, orientation="horizontal")
    cb.set_label("Grad-CAM relevance (normalised per image)", fontsize=7.5, labelpad=2); cb.ax.tick_params(labelsize=7)
    for ext, kw in (("png", dict(dpi=600)), ("pdf", {})):
        fig.savefig(f"{OUT_DIR}/fig_gradcam_{k}.{ext}", bbox_inches="tight", pad_inches=0.08, **kw)
    plt.close(fig)
    print(f"figure {k} (confidence quantile {q:.2f}) -> {OUT_DIR}/fig_gradcam_{k}.png / .pdf")
    display(IPImage(f"{OUT_DIR}/fig_gradcam_{k}.png", width=800))
json.dump(log, open(f"{OUT_DIR}/gradcam_cases.json", "w"), indent=2)
print("cases written to", f"{OUT_DIR}/gradcam_cases.json")

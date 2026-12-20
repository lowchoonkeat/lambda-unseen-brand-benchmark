"""Shared pipeline: data, brand normalisation, brand mask, folds, nested kernel ridge.

Every experiment in revision/experiments imports this module so that all protocols use the same
preprocessing, the same brand key and the same tuning rule.
"""
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "revision" / "results"
PREDS = RES / "preds"
FEAT = RES / "features"
EXCLUDED = {253, 1128}  # corrupted audio streams (same exclusion as the submitted paper)
SEEDS = list(range(1001, 1021))
ALPHAS = np.array([0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000], dtype=np.float32)
DEV = "cuda"

SCENE_KEYS = ["Description", "Emotions", "Tags", "Text Shown", "Tone", "Photography Style",
              "Visual Complexity", "Colors"]

# Brand strings that are truncated in the released metadata (checked against titles/audio; see NOTES).
TRUNCATED = {"w": ["Grainger", "W.W. Grainger", "WW Grainger"],
             "t": ["T. Rowe Price", "T Rowe Price", "TRowePrice", "Rowe Price"],
             "d": ["D.R. Horton", "DR Horton", "D R Horton", "Horton"],
             "j": ["J.P. Morgan", "JP Morgan", "JPMorgan", "J.P.Morgan", "J.B. Hunt", "JB Hunt"]}
# Hand-written short and alternative forms (keys are alphanumeric lower-case brand keys).
EXTRA = {
    "abbottlaboratories": ["Abbott"], "academysportsandoutdoors": ["Academy Sports"],
    "activisionblizzard": ["Activision", "Blizzard"], "advanceautoparts": ["Advance Auto Parts", "Advance Auto"],
    "airproductschemicals": ["Air Products"], "allyfinancial": ["Ally"], "americanairlinesgroup": ["American Airlines"],
    "americanfamilyinsurance": ["American Family"], "arrowelectronics": ["Arrow"],
    "averydennison": ["Avery"], "bankofamerica": ["BofA"], "baskinsandrobins": ["Baskin Robbins", "Baskin-Robbins"],
    "bathbodyworks": ["Bath and Body Works"], "bedbathbeyond": ["Bed Bath and Beyond", "Bed Bath & Beyond", "Bed Bath Beyond"],
    "bjswholesaleclub": ["BJ's", "BJs"], "boarshead": ["Boar's Head"], "burtsbees": ["Burt's Bees"],
    "caseysgeneralstores": ["Casey's"], "capitalone": ["Capital One"], "cardinalhealth": ["Cardinal Health"],
    "carrabbasitaliangrill": ["Carrabba's", "Carrabbas"], "chickfila": ["Chick-fil-A", "Chick fil A"],
    "ciscosystems": ["Cisco"], "cocacola": ["Coke", "Coca-Cola"], "colgatepalmolive": ["Colgate", "Palmolive"],
    "columbiasportswear": ["Columbia"], "commscopeholding": ["CommScope"], "conagrabrands": ["Conagra"],
    "consolidatededison": ["Con Edison", "ConEd"], "deltaairlines": ["Delta"], "dickssportinggoods": ["Dick's", "Dicks"],
    "discoverfinancialservices": ["Discover"], "dteenergy": ["DTE"], "cmsenergy": ["CMS Energy"],
    "eastmanchemical": ["Eastman"], "edisoninternational": ["Edison"], "esteelauder": ["Estee Lauder", "Estée Lauder"],
    "exxonmobil": ["Exxon Mobil", "Exxon", "Mobil"], "farmersinsuranceexchange": ["Farmers Insurance", "Farmers"],
    "fifththirdbancorp": ["Fifth Third", "5/3"], "footlocker": ["Foot Locker"], "fordmotorcompany": ["Ford"],
    "fritolay": ["Frito-Lay", "Frito Lay"], "guardianlifeofamerica": ["Guardian Life", "Guardian"],
    "hartfordfinancialservices": ["The Hartford", "Hartford"], "henryschein": ["Henry Schein"],
    "homedepot": ["Home Depot"], "hormelfoods": ["Hormel"], "huntingtoningalls": ["Huntington Ingalls"],
    "jacobsengineeringgroup": ["Jacobs"], "johnsonjohnson": ["Johnson and Johnson", "J&J"],
    "kelloggs": ["Kellogg's", "Kellogg"], "keurigdrpepper": ["Keurig", "Dr Pepper"], "kimberlyclark": ["Kimberly Clark"],
    "kohls": ["Kohl's"], "lorealparis": ["L'Oreal", "L'Oréal", "Loreal"], "l3harristechnologies": ["L3Harris", "L3 Harris"],
    "lays": ["Lay's"], "leidosholdings": ["Leidos"], "libertymutual": ["Liberty Mutual", "LiMu"],
    "lithiamotors": ["Lithia"], "lockheedmartin": ["Lockheed"], "louisvuitton": ["Vuitton"],
    "lowes": ["Lowe's"], "mtbank": ["M&T"], "maccosmetics": ["MAC Cosmetics"], "macys": ["Macy's"],
    "massachusettsmutual": ["MassMutual", "Mass Mutual"], "mccain": ["McCain"], "mcdonalds": ["McDonald's", "McDonald"],
    "mercedesbenz": ["Mercedes"], "microntechnology": ["Micron"], "molinahealthcare": ["Molina"],
    "molsoncoors": ["Molson Coors", "Coors", "Molson"], "mondelezinternational": ["Mondelez", "Mondelēz"],
    "mutualofomaha": ["Mutual of Omaha"], "newyorklifeinsurance": ["New York Life"],
    "northropgrumman": ["Northrop Grumman", "Northrop"], "northwesternmutual": ["Northwestern Mutual"],
    "oreillyautomotive": ["O'Reilly", "OReilly"], "otisworldwide": ["Otis"], "owenscorning": ["Owens Corning"],
    "perduefarms": ["Perdue"], "proctergamble": ["P&G", "Procter and Gamble"], "prudentialfinancial": ["Prudential"],
    "publixsupermarkets": ["Publix"], "questdiagnostics": ["Quest"],
    "qurateretail": ["Qurate", "QVC", "HSN"], "ralphlauren": ["Ralph Lauren", "Polo"], "redbull": ["Red Bull"],
    "regionsfinancial": ["Regions"], "republicservices": ["Republic Services"], "riteaid": ["Rite Aid"],
    "rockwellautomation": ["Rockwell"], "rollsroyce": ["Rolls-Royce"], "sapconcur": ["Concur", "SAP"],
    "sherwinwilliams": ["Sherwin Williams", "Sherwin"], "solarcity": ["Solar City"],
    "sonicautomotive": ["Sonic Automotive", "Sonic"],
    "southwestairlines": ["Southwest"], "sproutsfarmersmarket": ["Sprouts"], "stanleyblackdecker": ["Stanley Black and Decker", "Stanley", "Black and Decker", "DeWalt"],
    "statefarminsurance": ["State Farm"], "synchronyfinancial": ["Synchrony"], "tenethealthcare": ["Tenet"],
    "texasinstruments": ["Texas Instruments"], "thebodyshop": ["Body Shop"], "thecoffeebeantealeaf": ["Coffee Bean"],
    "thefarmersdog": ["Farmer's Dog"], "thenewyorktimes": ["New York Times", "NYTimes", "NY Times"],
    "thermofisherscientific": ["Thermo Fisher", "ThermoFisher"], "thriventfinancialforlutherans": ["Thrivent"],
    "tollbrothers": ["Toll Brothers"], "tractorsupply": ["Tractor Supply"], "truistfinancial": ["Truist"],
    "tysonfoods": ["Tyson"], "ubertechnologies": ["Uber"], "ultabeauty": ["Ulta"], "unitedparcelservice": ["UPS"],
    "usfoods": ["US Foods"], "voyafinancial": ["Voya"], "waltdisney": ["Disney"], "wellsfargo": ["Wells Fargo"],
    "westerndigital": ["Western Digital", "WD"], "williamssonoma": ["Williams Sonoma"], "xpologistics": ["XPO"],
    "gianteagle": ["Giant Eagle"], "generalelectric": ["GE"], "americanexpress": ["Amex", "AmEx"],
    "unionpacific": ["Union Pacific"], "bectondickinson": ["BD"], "discover": ["Discover"],
}


def brand_key(s):
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def aliases(brand):
    key = brand_key(brand)
    if key in TRUNCATED:
        return list(TRUNCATED[key])  # never mask the bare letter
    b = brand.strip()
    forms = {b, re.sub(r"(?<=[a-z])(?=[A-Z])", " ", b)}
    forms.update(EXTRA.get(key, []))
    return sorted((f for f in forms if len(brand_key(f)) >= 2), key=len, reverse=True)


SEP = r"""[\s\-_\.'’",/\\]*"""  # spaces, hyphens, quotes, list commas (OCR word lists)
AND = r"(?:&amp;|&|and)?"


# short names that occur glued to other tokens in OCR output (AdobeStock, YCigna, ...)
GLUED = {"adobe", "cigna", "xerox", "lexus", "fedex", "gucci", "ebay", "rolex"}


def alias_pattern(alias):
    if len(brand_key(alias)) >= 6 or brand_key(alias) in GLUED:
        # long names: letters may be split by separators (OCR lists, hashtags, compounds)
        chunks = [c for c in re.split(r"&|\band\b", alias, flags=re.I) if brand_key(c)]
        return (SEP + AND + SEP).join(SEP.join(brand_key(c)) for c in chunks)
    toks = re.findall(r"[^\W_]+|&", alias)
    parts = [r"(?:&amp;|&|and)" if t == "&" else re.escape(t) for t in toks]
    return r"(?<![A-Za-z0-9])" + SEP.join(parts) + r"(?:['’]?s)?(?![A-Za-z0-9])"


def mask(text, brand):
    pats = [alias_pattern(a) for a in aliases(brand)]
    if not pats:
        return text
    return re.sub("|".join(pats), " [BRAND] ", text, flags=re.I)


def raw_text(d):
    parts = [str(d.get("Title", "")), str(d.get("Audio", "")), str(d.get("Pace", "")), str(d.get("Duration", ""))]
    for s in list(d.get("Scenes", []) if d.get("Scenes", None) is not None else []):
        if isinstance(s, dict):
            parts.extend(str(s.get(k, "")) for k in SCENE_KEYS)
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


@lru_cache(maxsize=1)
def load_meta():
    frames = [pd.read_parquet(ROOT / "data" / "metadata" / f"{s}-00000-of-00001.parquet").assign(split=s)
              for s in ("train", "test")]
    df = pd.concat(frames, ignore_index=True)
    df = df[~df.video_id.isin(EXCLUDED)].reset_index(drop=True)
    df["brand"] = df.ad_details.map(lambda d: str(d.get("Brand", "")))
    df["bkey"] = df.brand.map(brand_key)
    df["y"] = df.recall_score.astype(float)
    df["text_raw"] = df.ad_details.map(raw_text)
    df["text_masked"] = [re.sub(r"\s+", " ", mask(t, b)).strip() for t, b in zip(df.text_raw, df.brand)]
    assert len(df) == 2181
    # '#NAME?' is a spreadsheet artefact, not a shared video: give every such ad its own id
    bad = df.youtube_id.astype(str).str.startswith("#")
    df.loc[bad, "youtube_id"] = "bad_" + df.video_id[bad].astype(str)
    return df


def l2(x):
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)).astype(np.float32)


@lru_cache(maxsize=None)
def feature(name):
    """Per-ad dense representation aligned with load_meta(), L2-normalised (stateless per row)."""
    ids = load_meta().video_id.to_numpy()

    def aligned(path, key="features"):
        z = np.load(path)
        pos = {int(v): i for i, v in enumerate(z["video_id"])}
        return z[key][[pos[int(v)] for v in ids]].astype(np.float32)

    f = ROOT / "features"
    if name == "clip":
        return l2(aligned(f / "openclip_vit_b32_laion2b" / "video_mean_features_fp16.npz"))
    if name == "clap":
        return l2(aligned(f / "clap_htsat_unfused" / "audio_mean_features_fp16.npz"))
    if name == "dino":
        return l2(aligned(f / "dinov2_vitb14" / "video_mean_features_fp16.npz"))
    if name == "vmae":
        return l2(aligned(FEAT / "videomae_clips.npz").mean(1))
    if name == "vmae4":
        return l2(aligned(FEAT / "videomae_clips.npz").reshape(len(ids), -1))
    if name == "mpnet":
        return l2(aligned(FEAT / "mpnet_masked.npz"))
    if name == "meansd":
        x = feature("concat8").reshape(len(ids), 8, -1)
        x = x / np.maximum(np.linalg.norm(x, axis=2, keepdims=True), 1e-12)
        return l2(np.hstack([x.mean(1), x.std(1)]))
    if name == "meta":  # stateless one-hot coding of release metadata (no brand, no target)
        d = load_meta().ad_details
        cols = {"orientation": d.map(lambda a: str(a.get("Orientation", ""))),
                "pace": d.map(lambda a: str(a.get("Pace", ""))),
                "duration": pd.cut(pd.to_numeric(d.map(lambda a: str(a.get("Duration")).split()[0]), errors="coerce"),
                                   [-1, 15, 30, 45, 60, 90, 120, 1e9]).astype(str),
                "scenes": pd.cut(d.map(lambda a: len(a["Scenes"]) if a.get("Scenes") is not None else 0),
                                 [-1, 3, 6, 10, 15, 25, 1e9]).astype(str)}
        return l2(pd.get_dummies(pd.DataFrame(cols)).to_numpy(np.float32))
    if name == "concat8":
        z = np.load(f / "openclip_vit_b32_laion2b" / "frame_features_fp16.npz")
        order = np.lexsort((z["frame_number"], z["video_id"]))
        vids = z["video_id"][order][::8]
        x = z["features"][order].astype(np.float32).reshape(len(vids), -1)
        pos = {int(v): i for i, v in enumerate(vids)}
        return l2(x[[pos[int(v)] for v in ids]])
    raise KeyError(name)


# ---------------------------------------------------------------- folds
def greedy_group_folds(groups, k, rng, strata=None):
    """Brand-disjoint folds balanced by ad count. No target information unless strata is given."""
    groups = np.asarray(groups)
    uniq, counts = np.unique(groups, return_counts=True)
    order = rng.permutation(len(uniq))
    if strata is not None:
        order = sorted(order, key=lambda i: strata[uniq[i]])
    load = np.zeros(k)
    fmap = {}
    for i in order:
        cand = np.flatnonzero(load == load.min())
        f = int(rng.choice(cand))
        fmap[uniq[i]] = f
        load[f] += counts[i]
    return np.array([fmap[g] for g in groups])


def folds(protocol, seed, groups=None):
    df = load_meta()
    g = df.bkey.to_numpy() if groups is None else groups
    if protocol == "random":
        rng = np.random.default_rng(seed)
        f = np.empty(len(df), int)
        f[rng.permutation(len(df))] = np.arange(len(df)) % 5
        return f
    if protocol == "plain":
        return greedy_group_folds(g, 5, np.random.default_rng(seed))
    if protocol == "strat":  # the submitted paper's manifests (quartiles of brand mean score)
        m = pd.read_csv(ROOT / "results" / "stage3" / "folds" / f"folds_seed_{seed}.csv").set_index("video_id").fold
        return m.loc[df.video_id].to_numpy() - 1
    if protocol == "lobo":
        return np.unique(g, return_inverse=True)[1]
    raise KeyError(protocol)


def inner_folds(tr, seed, fold, groups=None):
    g = load_meta().bkey.to_numpy() if groups is None else groups
    return greedy_group_folds(g[tr], 3, np.random.default_rng([seed, fold, 7]))


# ---------------------------------------------------------------- metrics
def spear(a, b):
    """Spearman correlation; NaN (undefined) when either input is constant."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def spear_cols(P, y):
    ry = rankdata(y)
    ry = ry - ry.mean()
    R = rankdata(P, axis=0)
    R = R - R.mean(0)
    den = np.sqrt((R ** 2).sum(0) * (ry ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (R * ry[:, None]).sum(0) / den
    out[np.ptp(P, axis=0) == 0] = np.nan
    return out


# ---------------------------------------------------------------- kernel ridge
def linear_kernel(Xtr, Xte):
    a = torch.as_tensor(Xtr, device=DEV)
    b = torch.as_tensor(Xte, device=DEV)
    return a @ a.T, b @ a.T


def tfidf_kernel(texts_tr, texts_te):
    vec = TfidfVectorizer(min_df=2, max_df=0.98, ngram_range=(1, 2), max_features=30000,
                          sublinear_tf=True, dtype=np.float32)
    A = vec.fit_transform(texts_tr)
    B = vec.transform(texts_te)
    return (torch.as_tensor((A @ A.T).toarray(), device=DEV),
            torch.as_tensor((B @ A.T).toarray(), device=DEV))


def center(K, Kt):
    """Centre train and test kernels with training statistics only (equals Ridge with intercept)."""
    col = K.mean(0)
    mm = col.mean()
    return K - col[None, :] - col[:, None] + mm, Kt - Kt.mean(1, keepdim=True) - col[None, :] + mm


def kernels(blocks, tr, te, text=None):
    df = load_meta()
    text = df.text_masked.to_numpy() if text is None else text
    out = {}
    for b in blocks:
        K, Kt = tfidf_kernel(text[tr], text[te]) if b == "tfidf" else linear_kernel(feature(b)[tr], feature(b)[te])
        out[b] = center(K, Kt)
    return out


def ridge_path(ks, weights, ytr, alphas=ALPHAS):
    """Predictions on the test kernel for every alpha, shape (n_test, n_alpha)."""
    K = sum((w * w) * ks[b][0] for b, w in weights.items() if w)
    Kt = sum((w * w) * ks[b][1] for b, w in weights.items() if w)
    L, V = torch.linalg.eigh(K)
    yt = torch.as_tensor(ytr, dtype=K.dtype, device=DEV)
    mu = yt.mean()
    a = torch.as_tensor(alphas, dtype=K.dtype, device=DEV)
    coef = (V.T @ (yt - mu))[:, None] / (L.clamp_min(0)[:, None] + a[None, :])
    return ((Kt @ V) @ coef + mu).cpu().numpy().astype(np.float64)


def nested_ridge(models, tr, te, inner, y=None, text=None, score_fn=None):
    """models: {name: [ {block: weight}, ... ]}. Returns {name: (pred_te, chosen dict)}.

    Selection: highest mean inner Spearman over 3 inner folds; ties by lowest RMSE.
    Undefined inner correlations count as -1 (only happens for constant predictions).
    """
    y = load_meta().y.to_numpy() if y is None else y
    blocks = sorted({b for g in models.values() for w in g for b, v in w.items() if v})
    scores = {m: np.zeros((len(g), len(ALPHAS))) for m, g in models.items()}
    errs = {m: np.zeros((len(g), len(ALPHAS))) for m, g in models.items()}
    for f in np.unique(inner):
        itr, iva = tr[inner != f], tr[inner == f]
        ks = kernels(blocks, itr, iva, text)
        for m, grid in models.items():
            for i, w in enumerate(grid):
                P = ridge_path(ks, w, y[itr])
                s = spear_cols(P, y[iva]) if score_fn is None else score_fn(P, iva)
                scores[m][i] += np.nan_to_num(s, nan=-1.0) / 3
                errs[m][i] += np.sqrt(((P - y[iva][:, None]) ** 2).mean(0)) / 3
    ks = kernels(blocks, tr, te, text)
    out = {}
    for m, grid in models.items():
        key = np.round(scores[m], 7) - 1e-9 * errs[m]
        i, j = np.unravel_index(np.argmax(key), key.shape)
        pred = ridge_path(ks, grid[i], y[tr], ALPHAS[j:j + 1])[:, 0]
        out[m] = (pred, {**{f"w_{b}": v for b, v in grid[i].items()}, "alpha": float(ALPHAS[j]),
                         "inner_score": float(scores[m][i, j])})
    return out


# seven modality combinations of the submitted paper
WV, WA = [0.25, 0.5, 1.0, 2.0, 4.0], [0.1, 0.25, 0.5, 1.0, 2.0]
SEVEN = {
    "Text": [{"tfidf": 1.0}],
    "Visual": [{"clip": 1.0}],
    "Audio": [{"clap": 1.0}],
    "Text+Visual": [{"tfidf": 1.0, "clip": v} for v in WV],
    "Text+Audio": [{"tfidf": 1.0, "clap": a} for a in WA],
    "Visual+Audio": [{"clip": 1.0, "clap": a} for a in WA],
    "Text+Visual+Audio": [{"tfidf": 1.0, "clip": v, "clap": a} for v in WV for a in WA],
}


def run_cv(name, models, protocol, seeds, groups=None, text=None, train_filter=None, verbose=True):
    """Outer CV, one parquet of out-of-fold predictions per seed (resumable)."""
    df = load_meta()
    vid = df.video_id.to_numpy()
    PREDS.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        out = PREDS / f"{name}__{protocol}__{seed}.parquet"
        if out.exists():
            continue
        fold = folds(protocol, seed, groups)
        rows, hp = [], []
        for f in np.unique(fold):
            te = np.flatnonzero(fold == f)
            tr = np.flatnonzero(fold != f)
            if train_filter is not None:
                tr = train_filter(tr, seed, f)
            res = nested_ridge(models, tr, te, inner_folds(tr, seed, int(f), groups), text=text)
            for m, (pred, chosen) in res.items():
                rows.append(pd.DataFrame({"video_id": vid[te], "model": m, "fold": int(f), "y_hat": pred}))
                hp.append({"model": m, "fold": int(f), "n_train": len(tr), "n_test": len(te), **chosen})
        d = pd.concat(rows, ignore_index=True)
        d["protocol"], d["seed"] = protocol, seed
        pd.DataFrame(hp).assign(protocol=protocol, seed=seed).to_csv(out.with_suffix(".hp.csv"), index=False)
        d.to_parquet(out, index=False)
        if verbose:
            print(name, protocol, seed, "done", flush=True)


def load_preds(name, protocol):
    """{model: (n_seeds x 2181) prediction matrix aligned with load_meta()}, and seed list."""
    df = load_meta()
    files = sorted(PREDS.glob(f"{name}__{protocol}__*.parquet"))
    if not files:
        raise FileNotFoundError(f"{name} {protocol}")
    seeds = [int(f.stem.split("__")[-1]) for f in files]
    out = {}
    for f in files:
        d = pd.read_parquet(f)
        for m, g in d.groupby("model", sort=False):
            out.setdefault(m, []).append(g.set_index("video_id").y_hat.reindex(df.video_id).to_numpy())
    return {m: np.stack(v) for m, v in out.items()}, seeds

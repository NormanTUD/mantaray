#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
#   "scipy>=1.11",
#   "scikit-learn>=1.4",
#   "torch>=2.2",
#   "transformers>=4.40",
#   "safetensors>=0.4",
#   "tokenizers>=0.15",
#   "huggingface-hub>=0.23",
# ]
# ///
"""MANTA — a living atlas of Vietoris–Rips manifolds in transformer layers.

Run with uv (dependencies install themselves):
    uv run manta_manifold.py

Or with a normal Python interpreter:
    python3 manta_manifold.py

If core dependencies are missing, the script re-executes itself through uv.
Use --demo for instant synthetic control runs without downloading any weights.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs


def _bootstrap_runtime() -> None:
    demo_requested = "--demo" in sys.argv or os.environ.get("MANTA_DEMO") == "1"
    numpy_fallback = os.environ.get("MANTA_NUMPY_GPT2") == "1"
    core = ["numpy", "scipy", "sklearn"]
    model = ["torch", "transformers", "safetensors", "tokenizers", "huggingface_hub"]
    missing_core = [m for m in core if importlib.util.find_spec(m) is None]
    missing_model = [m for m in model if importlib.util.find_spec(m) is None]
    needs_install = bool(missing_core) or (not demo_requested and not numpy_fallback and bool(missing_model))
    if not needs_install:
        return
    if os.environ.get("MANTA_BOOTSTRAPPED") == "1" or "--no-bootstrap" in sys.argv:
        if numpy_fallback and not missing_core:
            return
        sys.exit(
            "MANTA: fehlende Python-Pakete: "
            + ", ".join(missing_core + ([] if demo_requested else missing_model))
            + "\nStarte mit `uv run manta_manifold.py` oder installiere die Abhängigkeiten aus dem Skriptkopf."
        )
    uv = shutil.which("uv")
    if uv:
        env = os.environ.copy()
        env["MANTA_BOOTSTRAPPED"] = "1"
        argv = [uv, "run", "--script", os.path.abspath(__file__), *sys.argv[1:]]
        os.execvpe(uv, argv, env)
    sys.exit(
        "MANTA: Abhängigkeiten fehlen und `uv` wurde nicht gefunden.\n"
        "Installiere uv (https://docs.astral.sh/uv/) oder die Pakete aus dem Skriptkopf."
    )


_bootstrap_runtime()

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import KernelPCA
from sklearn.manifold import Isomap, MDS, SpectralEmbedding
from sklearn.neighbors import kneighbors_graph


MAX_TOKENS = 32
MIN_TOKENS = 4
DEFAULT_MODEL = "distilgpt2"
DEFAULT_REDUCTION = "pca"
DEFAULT_SEED = 42
DEFAULT_PROMPT = "The manta ray glides through the deep blue ocean like a living wing."


class UserError(Exception):
    pass


PROMPT_POOL = [
    "The manta ray glides through the deep blue ocean like a living wing.",
    "A transformer folds meaning into shapes that drift between its layers.",
    "Memory is a coastline redrawn by every tide of attention.",
    "Small models dream in bright fragments of language.",
    "The geometry of thought bends softly toward the light.",
    "Every token leaves a trace in the architecture of the sea.",
    "Language is a cloud of points learning how to move.",
    "The ocean remembers every wave that crossed its surface.",
    "A curve becomes a wing when the distance is just right.",
    "Inside the network, words gather like fish in a silver school.",
    "The lanternfish carries its own small sun through the dark.",
    "Between two layers, a manifold opens like a hand.",
    "Randomness is only structure we have not measured yet.",
    "The shape of a sentence changes as it is being understood.",
    "Deep water holds the blueprints of every moving thing.",
    "Attention flows along the edges of a hidden constellation.",
    "A thought swims through twelve rooms of light.",
    "Whales sing in coordinates we are only beginning to draw.",
    "The smallest model still contains an ocean.",
    "Meaning ripples outward from a single bright point.",
]

MODEL_PRESETS: list[dict[str, Any]] = [
    {
        "id": "roneneldan/TinyStories-1M",
        "label": "TinyStories 1M",
        "params": "1M",
        "layers": 8,
        "hidden": 64,
        "tag": "winzig",
        "note": "Extrem winziges GPT-Neo: 8 Schichten, 64d. Der kleinste Kandidat – perfekt für schnelle CPU-Läufe.",
    },
    {
        "id": "roneneldan/TinyStories-8M",
        "label": "TinyStories 8M",
        "params": "8M",
        "layers": 8,
        "hidden": 256,
        "tag": "flink",
        "note": "Winziges GPT-Neo, 8 Schichten, 256d. Sofort auf CPU – im Training nur Kindergeschichten.",
    },
    {
        "id": "distilgpt2",
        "label": "DistilGPT-2",
        "params": "82M",
        "layers": 6,
        "hidden": 768,
        "tag": "Start",
        "note": "Der ausgewogene Einstieg: 6 Schichten, 768d, schnelle CPU-Inferenz, gut erforschte Geometrie.",
    },
    {
        "id": "EleutherAI/pythia-70m-deduped",
        "label": "Pythia 70M",
        "params": "70M",
        "layers": 6,
        "hidden": 512,
        "tag": "leicht",
        "note": "Interpretierbarkeits-Liebling: 6 Schichten, 512d, trainiert auf dedupliziertem The Pile.",
    },
    {
        "id": "gpt2",
        "label": "GPT-2",
        "params": "124M",
        "layers": 12,
        "hidden": 768,
        "tag": "klassisch",
        "note": "Die Referenz aus der Anisotropie-Forschung: 12 Schichten, 768d.",
    },
    {
        "id": "facebook/opt-125m",
        "label": "OPT 125M",
        "params": "125M",
        "layers": 12,
        "hidden": 768,
        "tag": "Decoder",
        "note": "OPT-125M: 12 Schichten, 768d, mit eigener finaler LayerNorm – gut für Logit-Lens.",
    },
    {
        "id": "EleutherAI/pythia-160m-deduped",
        "label": "Pythia 160M",
        "params": "160M",
        "layers": 12,
        "hidden": 768,
        "tag": "Forschung",
        "note": "12 Schichten, 768d, mit öffentlich dokumentiertem Trainingsverlauf.",
    },
    {
        "id": "HuggingFaceTB/SmolLM2-135M",
        "label": "SmolLM2 135M",
        "params": "135M",
        "layers": 30,
        "hidden": 576,
        "tag": "tief",
        "note": "30 Schichten, 576d: tiefer Morph-Parcours, auf CPU noch handhabbar.",
    },
    {
        "id": "Qwen/Qwen2.5-0.5B",
        "label": "Qwen2.5 0.5B",
        "params": "0.5B",
        "layers": 24,
        "hidden": 896,
        "tag": "schwer",
        "note": "24 Schichten, 896d. Größer – der erste Lauf braucht Geduld, RAM und ~1 GB Download.",
    },
]

NEO_MODELS = {
    "roneneldan/TinyStories-8M",
    "roneneldan/TinyStories-1M",
    "roneneldan/TinyStories-33M",
}


SYNTHETIC_MODEL: dict[str, Any] = {
    "id": "synthetic",
    "label": "Synthetischer Kontrollfall",
    "params": "0",
    "layers": 12,
    "hidden": 64,
    "tag": "sofort",
    "note": "Deterministische Zufallsgeometrie aus Seed + Prompt. Kein Modell, kein Download – der Nullvergleich.",
}

REDUCTIONS: list[dict[str, str]] = [
    {
        "id": "pca",
        "label": "PCA · gemeinsame Basis",
        "short": "PCA",
        "note": "Eine gemeinsame 3D-Hauptachse für alle Schichten. Am kohärentesten für den Morph.",
    },
    {
        "id": "pca_layer",
        "label": "PCA · pro Schicht",
        "short": "PCA/Layer",
        "note": "Eigene 3D-Hauptebene pro Schicht, per Procrustes an die Vorschicht ausgerichtet – vergleichbare Größe, kohärenter Morph.",
    },
    {
        "id": "kernel_pca",
        "label": "Kernel-PCA · RBF",
        "short": "Kernel-PCA",
        "note": "Nichtlineare RBF-Projektion pro Schicht; Nachbarschichten werden per Procrustes ausgerichtet.",
    },
    {
        "id": "isomap",
        "label": "Isomap · geodesisch",
        "short": "Isomap",
        "note": "Geodätische Abstände auf dem k-NN-Graphen; pro Schicht gefittet, dann Procrustes-aligniert.",
    },
    {
        "id": "mds",
        "label": "MDS · metrisch",
        "short": "MDS",
        "note": "Stress-minimierende Einbettung der euklidischen Distanzen; pro Schicht + Procrustes.",
    },
    {
        "id": "laplacian",
        "label": "Laplacian Eigenmaps",
        "short": "Laplacian",
        "note": "Spektrales Nachbarschaftsmodell; pro Schicht + Procrustes. Braucht einen verbundenen Graphen.",
    },
    {
        "id": "random",
        "label": "Random Projection",
        "short": "Random",
        "note": "Zufällige orthogonale 3D-Projektion, seed-gesteuert – der rohe Kontrollblick auf die Geometrie.",
    },
]

CITATIONS: list[dict[str, str]] = [
    {
        "tag": "TDA",
        "authors": "Ghrist",
        "year": "2008",
        "title": "Barcodes: The persistent topology of data",
        "finding": "Die persistente Homologie einer Vietoris–Rips-Filtration liest verbundene Komponenten (H₀) und Schleifen (H₁) über alle Distanzskalen hinweg.",
        "url": "https://doi.org/10.1090/S0273-0979-07-01191-3",
    },
    {
        "tag": "GPT-2 · BERT",
        "authors": "Ethayarajh",
        "year": "2019",
        "title": "How Contextual are Contextualized Word Representations?",
        "finding": "In ELMo, BERT und GPT-2 sind kontextualisierte Repräsentationen in jeder Schicht anisotrop; obere Schichten werden kontextspezifischer.",
        "url": "https://arxiv.org/abs/1909.00512",
    },
    {
        "tag": "Geometrie",
        "authors": "Valeriani, Doimo, Cuturello, Laio, Ansuini, Cazzaniga",
        "year": "2023",
        "title": "The geometry of hidden representations of large transformer models",
        "finding": "Die intrinsische Dimension der Hidden States expandiert in frühen Schichten, kontrahiert in mittleren und pendelt sich am Ende ein – über diverse Trainingsdomänen hinweg.",
        "url": "https://arxiv.org/abs/2302.00294",
    },
    {
        "tag": "Logit Lens",
        "authors": "nostalgebraist",
        "year": "2020",
        "title": "interpreting GPT: the logit lens",
        "finding": "Finale LayerNorm plus Unembedding auf Zwischenschichten zeigt, wie sich die Vorhersage des nächsten Tokens über die Schichten herausbildet.",
        "url": "https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens",
    },
    {
        "tag": "Layer",
        "authors": "Tenney, Das, Pavlick",
        "year": "2019",
        "title": "BERT Rediscovers the Classical NLP Pipeline",
        "finding": "Lineare Sonden verorten linguistische Verarbeitungsschritte (POS, Parsing, NER, Koreferenz) in einer geordneten Schichtfolge.",
        "url": "https://arxiv.org/abs/1905.05950",
    },
    {
        "tag": "LLM",
        "authors": "Gurnee & Tegmark",
        "year": "2023",
        "title": "Language Models Represent Space and Time",
        "finding": "Llama-2 lernt lineare Repräsentationen räumlicher und zeitlicher Koordinaten, die über Prompt-Variationen stabil bleiben.",
        "url": "https://arxiv.org/abs/2310.02207",
    },
]

CURATED_CHIPS = [PROMPT_POOL[0], PROMPT_POOL[4], PROMPT_POOL[11]]

_LOG_VERBOSE = False
_PROGRESS_LOCK = threading.Lock()
_PROGRESS: dict[str, Any] = {
    "clientId": None,
    "stage": "idle",
    "message": "Bereit.",
    "detail": "",
    "progress": 0.0,
    "active": False,
    "updated": 0.0,
}


def _set_progress(stage: str, message: str, progress: float, detail: str = "", active: bool = True) -> None:
    with _PROGRESS_LOCK:
        _PROGRESS.update(
            {
                "stage": stage,
                "message": message,
                "detail": detail,
                "progress": max(0.0, min(1.0, float(progress))),
                "active": bool(active),
                "updated": time.time(),
            }
        )


def _begin_progress(client_id: str, message: str, progress: float = 0.03) -> None:
    with _PROGRESS_LOCK:
        _PROGRESS.update(
            {
                "clientId": client_id or None,
                "stage": "request",
                "message": message,
                "detail": "",
                "progress": progress,
                "active": True,
                "updated": time.time(),
            }
        )


def _progress_snapshot(client_id: str | None) -> dict[str, Any]:
    with _PROGRESS_LOCK:
        snapshot = dict(_PROGRESS)
    if client_id and snapshot.get("clientId") != client_id:
        return {
            "clientId": client_id,
            "stage": "idle",
            "message": "",
            "detail": "",
            "progress": 0.0,
            "active": False,
            "updated": snapshot.get("updated", 0.0),
        }
    return snapshot


def _log(message: str, verbose_only: bool = False) -> None:
    if verbose_only and not _LOG_VERBOSE:
        return
    stamp = time.strftime("%H:%M:%S")
    print(f"[manta {stamp}] {message}", flush=True)


def _hf_cache_dir() -> str:
    if os.environ.get("HF_HOME"):
        return os.environ["HF_HOME"]
    if os.environ.get("XDG_CACHE_HOME"):
        return os.path.join(os.environ["XDG_CACHE_HOME"], "huggingface")
    return os.path.join(os.path.expanduser("~"), ".cache", "huggingface")


def _pkg_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "nicht installiert"


def _log_run_summary(run: dict[str, Any]) -> None:
    research = run.get("research", {})
    geom = run.get("geometry", {})
    model = run.get("model", {})
    tokens = run.get("tokens", [])
    layers = run.get("layers", [])
    id_vals = [v for v in research.get("intrinsic_dim", []) if v is not None]
    aniso_vals = [v for v in research.get("anisotropy", []) if v is not None]
    b0 = research.get("betti0_default") or []
    b1 = research.get("betti1_default") or []
    h1 = research.get("h1_total_persistence") or []
    id_range = f"{min(id_vals):.2f}–{max(id_vals):.2f}" if id_vals else "–"
    aniso_range = f"{min(aniso_vals):.2f}–{max(aniso_vals):.2f}" if aniso_vals else "–"
    h1_range = f"{min(h1):.3f}–{max(h1):.3f}" if h1 else "–"
    _log(
        f"Fertig in {run.get('elapsedMs', 0)} ms · {model.get('name', '?')} · "
        f"{len(tokens)} Tokens · {len(layers)} Ebenen · Reduktion {run.get('reduction')}"
    )
    _log(
        f"  Geometrie: dmax={float(geom.get('dmax', 0)):.3f} · ε₀={float(geom.get('epsDefault', 0)):.3f} "
        f"({float(geom.get('epsDefaultNorm', 0)) * 100:.0f} % von dmax) · extent={float(geom.get('extent', 0)):.2f}"
    )
    _log(
        f"  Topologie @ε₀: β₀={b0[:4]}… β₁={b1[:4]}… · H₁-Persistenz {h1_range}"
    )
    _log(f"  Metriken: intrinsische Dim {id_range} · Anisotropie {aniso_range}")
    nt = run.get("nextToken")
    if nt and nt.get("top"):
        top = ", ".join(f"{item['token']!r} {item['p'] * 100:.1f} %" for item in nt["top"][:3])
        _log(f"  Nächstes Token: {top} · Entropie {nt.get('entropy')} nats")
    for note in run.get("notes", []):
        _log(f"  Hinweis: {note}", verbose_only=True)


def _round_float(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, digits)


def _round_array(arr: np.ndarray, digits: int = 5) -> list[Any]:
    return np.round(np.asarray(arr, dtype=np.float64), digits).tolist()


def _layer_name(index: int) -> str:
    return "Embedding" if index == 0 else f"Schicht {index}"


def _normalize_prompt(prompt: str) -> str:
    return re.sub(r"\s+", " ", (prompt or "").strip())


def prompt_from_seed(seed: int) -> str:
    return PROMPT_POOL[seed % len(PROMPT_POOL)]


# ---------------------------------------------------------------------------
# Topology: exact H0/H1 persistence of the 2-skeleton of a Rips filtration
# ---------------------------------------------------------------------------


def rips_persistence_2skeleton(dist: np.ndarray) -> dict[str, Any]:
    n = int(dist.shape[0])
    edges: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            edges.append((float(dist[i, j]), i, j))
    edges.sort(key=lambda e: (e[0], e[1], e[2]))
    eidx: dict[tuple[int, int], int] = {}
    for idx, (_, i, j) in enumerate(edges):
        eidx[(i, j)] = idx
        eidx[(j, i)] = idx

    triangles: list[tuple[float, int, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            dij = float(dist[i, j])
            for k in range(j + 1, n):
                birth = max(dij, float(dist[i, k]), float(dist[j, k]))
                triangles.append((birth, i, j, k))
    triangles.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    n_edges = len(edges)
    n_tris = len(triangles)

    parent = list(range(n))
    size = [1] * n

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    is_tree = [False] * n_edges
    h0_deaths: list[float] = []
    for idx, (weight, i, j) in enumerate(edges):
        ri, rj = find(i), find(j)
        if ri != rj:
            if size[ri] < size[rj]:
                ri, rj = rj, ri
            parent[rj] = ri
            size[ri] += size[rj]
            is_tree[idx] = True
            h0_deaths.append(weight)

    basis: dict[int, int] = {}
    pivot_col: dict[int, int] = {}
    for ti, (_, i, j, k) in enumerate(triangles):
        col = (
            (1 << (n + eidx[(i, j)]))
            ^ (1 << (n + eidx[(i, k)]))
            ^ (1 << (n + eidx[(j, k)]))
        )
        while col:
            low = col.bit_length() - 1
            prev = basis.get(low)
            if prev is None:
                basis[low] = col
                pivot_col[low] = n + n_edges + ti
                break
            col ^= prev

    h1_intervals: list[tuple[float, float]] = []
    for idx, (weight, _, _) in enumerate(edges):
        if is_tree[idx]:
            continue
        col_index = pivot_col.get(n + idx)
        if col_index is None:
            death = float("inf")
        else:
            death = triangles[col_index - (n + n_edges)][0]
        h1_intervals.append((weight, death))
    h1_intervals.sort(key=lambda b: (b[0], -b[1]))

    return {
        "h0_deaths": h0_deaths,
        "h1_intervals": h1_intervals,
        "n_edges": n_edges,
        "n_tris": n_tris,
    }


def _betti_at(ph: dict[str, Any], n: int, eps: float) -> tuple[int, int]:
    b0 = n - sum(1 for w in ph["h0_deaths"] if w <= eps + 1e-12)
    b1 = sum(1 for b, d in ph["h1_intervals"] if b <= eps + 1e-12 and eps < d - 1e-12)
    return int(b0), int(b1)


# ---------------------------------------------------------------------------
# Layer-wise research metrics
# ---------------------------------------------------------------------------


def _two_nn_intrinsic_dim(x: np.ndarray) -> float:
    n = int(x.shape[0])
    if n < 4:
        return float("nan")
    d = float("nan")
    try:
        dist = squareform(pdist(x))
        np.fill_diagonal(dist, np.inf)
        two = np.partition(dist, 1, axis=1)[:, :2]
        r1 = two[:, 0]
        r2 = two[:, 1]
        valid = (r1 > 1e-12) & (r2 > r1 * (1.0 + 1e-9))
        if valid.sum() >= 3:
            mu = r2[valid] / r1[valid]
            mu = np.sort(mu)
            m = len(mu)
            cdf = (np.arange(1, m + 1) - 0.5) / m
            xlog = np.log(mu)
            ylog = np.log(1.0 - cdf)
            denom = float(np.sum(xlog * xlog))
            if denom > 1e-12:
                d = -float(np.sum(xlog * ylog)) / denom
    except Exception:
        d = float("nan")
    if not math.isfinite(d) or d <= 0:
        return float("nan")
    return float(np.clip(d, 0.5, max(0.5, min(x.shape[1], n - 1.0))))


def layer_research_metrics(hidden: np.ndarray) -> dict[str, float | None]:
    h = np.asarray(hidden, dtype=np.float64)
    n, dim = h.shape

    norms = np.linalg.norm(h, axis=1, keepdims=True)
    h_norm = h / np.maximum(norms, 1e-12)
    cos = h_norm @ h_norm.T
    if n > 1:
        off = cos[~np.eye(n, dtype=bool)]
        anisotropy = float(np.mean(off)) if off.size else float("nan")
    else:
        anisotropy = float("nan")

    x = h - h.mean(axis=0, keepdims=True)
    try:
        singular = np.linalg.svd(x, compute_uv=False)
        eig = singular**2
        eig = eig[eig > 1e-15]
        if eig.size:
            p = eig / eig.sum()
            erank = float(np.exp(-np.sum(p * np.log(p))))
        else:
            erank = float("nan")
    except Exception:
        erank = float("nan")

    intrinsic = _two_nn_intrinsic_dim(x)
    return {
        "intrinsic": _round_float(intrinsic, 4),
        "effective_rank": _round_float(erank, 4),
        "anisotropy": _round_float(anisotropy, 5),
    }


# ---------------------------------------------------------------------------
# 3D projection and alignment
# ---------------------------------------------------------------------------


def _center_scale(x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64)
    y = y - y.mean(axis=0, keepdims=True)
    rms = math.sqrt(float(np.mean(np.sum(y * y, axis=1))))
    if not math.isfinite(rms) or rms < 1e-12:
        return y
    return y / rms


def _pca3_per_layer(x: np.ndarray) -> np.ndarray:
    x = _center_scale(x)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    k = min(3, u.shape[1])
    y = np.zeros((x.shape[0], 3), dtype=np.float64)
    y[:, :k] = u[:, :k] * s[:k]
    return y


def _connected_knn_k(x: np.ndarray, start_k: int) -> int:
    n = x.shape[0]
    for k in range(max(1, start_k), n):
        try:
            graph = kneighbors_graph(x, k, mode="connectivity", include_self=False)
            n_components, _ = connected_components(graph, directed=False)
            if n_components == 1:
                return k
        except Exception:
            continue
    return n - 1


def _reduce_layer(x: np.ndarray, method: str, seed: int) -> np.ndarray:
    n, _ = x.shape
    k = min(max(2, min(10, n - 2)), n - 1)
    if method == "kernel_pca":
        dist = squareform(pdist(x))
        med = float(np.median(dist[np.triu_indices(n, 1)])) if n > 1 else 1.0
        gamma = 1.0 / (2.0 * max(med * med, 1e-9))
        model = KernelPCA(n_components=3, kernel="rbf", gamma=gamma, eigen_solver="auto")
        return np.asarray(model.fit_transform(x), dtype=np.float64)
    if method == "isomap":
        kk = _connected_knn_k(x, k)
        model = Isomap(n_neighbors=kk, n_components=3)
        return np.asarray(model.fit_transform(x), dtype=np.float64)
    if method == "mds":
        dist = squareform(pdist(x))
        model = MDS(
            n_components=3,
            dissimilarity="precomputed",
            random_state=seed,
            n_init=2,
            max_iter=300,
        )
        return np.asarray(model.fit_transform(dist), dtype=np.float64)
    if method == "laplacian":
        kk = _connected_knn_k(x, k)
        model = SpectralEmbedding(
            n_components=3,
            affinity="nearest_neighbors",
            n_neighbors=kk,
            random_state=seed,
        )
        return np.asarray(model.fit_transform(x), dtype=np.float64)
    raise ValueError(f"unknown reduction {method}")


def _procrustes_align(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    h = source.T @ reference
    u, _, vt = np.linalg.svd(h)
    rotation = u @ vt
    return source @ rotation


def build_geometry(hidden_layers: list[np.ndarray], reduction: str, seed: int) -> dict[str, Any]:
    if reduction not in {r["id"] for r in REDUCTIONS}:
        raise UserError(f"Unbekannte Projektion: {reduction}")
    n_layers = len(hidden_layers)
    n_tokens = int(hidden_layers[0].shape[0])
    dim = int(hidden_layers[0].shape[1])
    if n_tokens < MIN_TOKENS:
        raise UserError(
            f"Der Satz ergibt nur {n_tokens} Tokens. Bitte mindestens {MIN_TOKENS} Tokens eingeben."
        )
    base = []
    for h in hidden_layers:
        x = np.asarray(h, dtype=np.float64)
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        base.append(_center_scale(x))
    fallback_layers: list[int] = []
    aligned = False

    if reduction in {"pca", "random"}:
        if reduction == "pca":
            stacked = np.vstack(base)
            try:
                _, _, vt = np.linalg.svd(stacked, full_matrices=False)
                comps = vt[:3].T
            except Exception:
                comps = np.eye(dim, 3)
            if comps.shape[1] < 3:
                comps = np.hstack([comps, np.zeros((dim, 3 - comps.shape[1]))])
            coords = [x @ comps for x in base]
        else:
            rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
            r = rng.normal(size=(dim, 3))
            q, _ = np.linalg.qr(r)
            coords = [x @ q for x in base]
    else:
        aligned = True
        raw: list[np.ndarray] = []
        for layer_index, x in enumerate(base):
            try:
                if reduction == "pca_layer":
                    y = _pca3_per_layer(x)
                else:
                    y = _reduce_layer(x, reduction, int(seed) + layer_index * 7919)
            except Exception:
                y = _pca3_per_layer(x)
                fallback_layers.append(layer_index)
            y = _center_scale(y)
            if not np.all(np.isfinite(y)):
                y = _center_scale(_pca3_per_layer(x))
                if layer_index not in fallback_layers:
                    fallback_layers.append(layer_index)
            raw.append(y)
        oriented: list[np.ndarray] = []
        for layer_index, y in enumerate(raw):
            if layer_index == 0:
                oriented.append(y)
            else:
                try:
                    oriented.append(_procrustes_align(y, oriented[-1]))
                except Exception:
                    oriented.append(y)
        coords = oriented

    arr = np.stack([np.asarray(c, dtype=np.float64) for c in coords], axis=0)
    arr = arr - arr.mean(axis=1, keepdims=True)
    layer_rms = np.sqrt(np.mean(np.sum(arr * arr, axis=2), axis=1))
    layer_rms = np.maximum(layer_rms, 1e-12)
    arr = arr / layer_rms[:, None, None]
    arr = arr - arr.mean(axis=1, keepdims=True)

    radii = np.linalg.norm(arr.reshape(-1, 3), axis=1)
    p95 = float(np.percentile(radii, 95)) if radii.size else 1.0
    if not math.isfinite(p95) or p95 < 1e-12:
        raise UserError("Die Projektion ist entartet (alle Punkte fallen zusammen).")
    scale = 1.45 / p95
    arr = arr * scale
    arr = arr - arr.mean(axis=1, keepdims=True)
    extent = float(np.max(np.linalg.norm(arr.reshape(-1, 3), axis=1)))

    per_layer_distances: list[np.ndarray] = []
    for layer_index in range(n_layers):
        d = squareform(pdist(arr[layer_index]))
        per_layer_distances.append(d[np.triu_indices(n_tokens, 1)])
    dmax = float(max(float(np.max(d)) for d in per_layer_distances))
    if not math.isfinite(dmax) or dmax < 1e-12:
        raise UserError("Die Punktwolke hat keinen messbaren Durchmesser.")
    q_levels = {"sparse": 0.22, "balanced": 0.38, "dense": 0.60}
    eps_q = {
        key: float(np.median([np.quantile(d, level) for d in per_layer_distances]))
        for key, level in q_levels.items()
    }
    eps_default = eps_q["balanced"]
    eps_default = float(np.clip(eps_default, 1e-6, dmax * 0.98))

    return {
        "coords": arr,
        "dmax": dmax,
        "eps_default": eps_default,
        "eps_default_norm": eps_default / dmax,
        "eps_quantiles": {k: float(np.clip(v / dmax, 0.0, 1.0)) for k, v in eps_q.items()},
        "scale": scale,
        "extent": extent,
        "aligned": aligned,
        "fallback_layers": fallback_layers,
        "reduction": reduction,
    }


# ---------------------------------------------------------------------------
# Synthetic control embeddings
# ---------------------------------------------------------------------------


def synthetic_tokens(prompt: str, seed: int) -> list[str]:
    words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9']+|[.,;:!?—–-]", prompt, flags=re.UNICODE)
    rng = random.Random(int(seed) ^ 0x5EED)
    extra = [
        "drift", "wing", "light", "tide", "memory", "curve", "ocean", "signal",
        "shadow", "current", "fold", "pearl", "blue", "quiet", "open", "deep",
    ]
    while len(words) < 8:
        words.append(rng.choice(extra))
    return words[:MAX_TOKENS]


def synthetic_hidden(tokens: list[str], seed: int, n_layers: int = 12, dim: int = 64) -> list[np.ndarray]:
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    n = len(tokens)
    s = np.linspace(0.0, 1.0, n)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    pair = np.arange(n) // 2
    rows = max(1, (n - 1) // 2)
    u = 2.0 * (pair / rows) - 1.0
    side = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    wing = np.maximum(0.0, 1.0 - np.abs(u) ** 1.75) ** 0.70
    span = 1.32 * u
    y0 = side * (0.78 * wing + 0.09 * np.sin(2.2 * u + phase))
    z0 = 0.34 * wing + 0.18 * side * np.sin(1.8 * u + phase) - 0.12 * np.abs(u)
    base_wing = np.stack([span, y0, z0], axis=1)

    extra = np.zeros((n, dim - 3), dtype=np.float64)
    for k in range(dim - 3):
        freq = rng.uniform(0.55, 5.2)
        ph = rng.uniform(0.0, 2.0 * math.pi)
        amp = rng.uniform(0.30, 0.85) * (0.56 ** k)
        extra[:, k] = amp * np.sin(2.0 * math.pi * freq * s + ph)
    token_offset = rng.normal(0.0, 0.045, size=(n, dim))

    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    w3 = q[:, :3]
    wx = q[:, 3:]

    layers: list[np.ndarray] = []
    for layer in range(n_layers + 1):
        a = layer / float(n_layers)
        twist = 0.95 * math.sin(math.pi * a * 1.12 + 0.28 * phase) + 0.55 * a
        roll = 0.72 * math.sin(2.0 * math.pi * a + phase)
        breathe = 1.0 + 0.28 * math.sin(2.0 * math.pi * a + 0.5 * phase)
        sweep = 0.25 * math.sin(2.0 * math.pi * a + phase)
        curl = 0.34 * math.sin(math.pi * a)

        wing_l = base_wing.copy()
        wing_l[:, 1] *= breathe
        wing_l[:, 0] += curl * wing_l[:, 1] * 0.5
        wing_l[:, 2] += curl * 0.5 * np.sin(wing_l[:, 0] * 1.4 + phase)

        cx, sx = math.cos(roll), math.sin(roll)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
        cy, sy = math.cos(twist * 0.65), math.sin(twist * 0.65)
        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        wing_l = wing_l @ ry.T @ rx.T
        wing_l[:, 0] += sweep * (wing_l[:, 1] ** 2 - float(np.mean(wing_l[:, 1] ** 2)))

        extra_l = extra * (0.36 + 0.46 * math.sin(math.pi * a + 0.2))
        extra_l = extra_l * math.cos(0.7 * a * math.pi) + np.roll(extra, 3, axis=1) * math.sin(0.7 * a * math.pi)
        hidden = wing_l @ w3.T + extra_l @ wx.T + token_offset * (0.25 + 0.5 * a)
        hidden += rng.normal(0.0, 0.012, size=hidden.shape)
        layers.append(hidden)
    return layers


# ---------------------------------------------------------------------------
# Run assembly
# ---------------------------------------------------------------------------


def _assemble_run(
    base: dict[str, Any],
    hidden_layers: list[np.ndarray],
    tokens: list[str],
    reduction: str,
    seed: int,
    started: float,
) -> dict[str, Any]:
    _log(f"Projektion: {reduction} · {len(tokens)} Punkte × {len(hidden_layers)} Snapshots …")
    _set_progress("projection", f"Projiziere {len(tokens)} Tokens × {len(hidden_layers)} Schichten in 3D ({reduction}) …", 0.72)
    _t_geom = time.perf_counter()
    geometry = build_geometry(hidden_layers, reduction, seed)
    coords = geometry["coords"]
    n_layers = len(hidden_layers)
    n_tokens = len(tokens)
    dmax = float(geometry["dmax"])
    eps_default = float(geometry["eps_default"])
    _log(
        f"  Projektion fertig ({time.perf_counter() - _t_geom:.2f}s) · "
        f"dmax={dmax:.3f} · ε₀={eps_default:.3f} ({geometry['eps_default_norm'] * 100:.0f} %) · "
        f"extent={geometry['extent']:.2f}"
        + (f" · PCA-Fallback in Schicht {geometry['fallback_layers']}" if geometry["fallback_layers"] else "")
    )

    raw_metrics = [layer_research_metrics(h) for h in hidden_layers]

    _set_progress("topology", "Baue Rips-Komplex und berechne H₁-Persistenz …", 0.84)
    h1_total: list[float | None] = []
    h1_longest: list[float | None] = []
    h1_bars: list[list[list[float]]] = []
    betti0_default: list[int] = []
    betti1_default: list[int] = []
    for layer_index in range(n_layers):
        dist = squareform(pdist(coords[layer_index]))
        ph = rips_persistence_2skeleton(dist)
        finite = [(b, d) for b, d in ph["h1_intervals"] if math.isfinite(d)]
        lengths = [max(0.0, d - b) for b, d in finite]
        h1_total.append(_round_float(sum(lengths), 5))
        h1_longest.append(_round_float(max(lengths) if lengths else 0.0, 5))
        bars = []
        for b, d in finite:
            if d - b > 1e-7:
                bars.append([round(b, 5), round(d, 5)])
        h1_bars.append(bars)
        b0, b1 = _betti_at(ph, n_tokens, eps_default)
        betti0_default.append(b0)
        betti1_default.append(b1)

    _log(f"  Topologie fertig · H₁-Persistenz {min(h1_total):.3f}–{max(h1_total):.3f} · β₁@ε₀ max {max(betti1_default)}")
    logit_lens = base.get("logit_lens")
    research: dict[str, Any] = {
        "intrinsic_dim": [m["intrinsic"] for m in raw_metrics],
        "effective_rank": [m["effective_rank"] for m in raw_metrics],
        "anisotropy": [m["anisotropy"] for m in raw_metrics],
        "h1_total_persistence": h1_total,
        "h1_longest": h1_longest,
        "h1_bars": h1_bars,
        "betti0_default": betti0_default,
        "betti1_default": betti1_default,
        "logit_lens_entropy": logit_lens["entropy"] if logit_lens else None,
        "logit_lens_top1": logit_lens["top1"] if logit_lens else None,
    }

    layers_payload = []
    for layer_index in range(n_layers):
        layer_metrics = {
            "intrinsic_dim": raw_metrics[layer_index]["intrinsic"],
            "effective_rank": raw_metrics[layer_index]["effective_rank"],
            "anisotropy": raw_metrics[layer_index]["anisotropy"],
            "h1_total_persistence": h1_total[layer_index],
            "h1_longest": h1_longest[layer_index],
            "betti0_default": betti0_default[layer_index],
            "betti1_default": betti1_default[layer_index],
        }
        layers_payload.append(
            {
                "name": _layer_name(layer_index),
                "coords": _round_array(coords[layer_index], 5),
                "metrics": layer_metrics,
            }
        )

    geometry_payload = {
        "dmax": _round_float(dmax, 6),
        "epsDefault": _round_float(eps_default, 6),
        "epsDefaultNorm": _round_float(geometry["eps_default_norm"], 5),
        "epsQuantiles": {k: _round_float(v, 5) for k, v in geometry["eps_quantiles"].items()},
        "scale": _round_float(geometry["scale"], 6),
        "extent": _round_float(geometry["extent"], 6),
        "aligned": bool(geometry["aligned"]),
        "fallbackLayers": geometry["fallback_layers"],
        "reduction": reduction,
        "nSnapshots": n_layers,
        "nTokens": n_tokens,
    }

    model_info = dict(base["model"])
    model_info.setdefault("name", model_info.get("label", model_info.get("id", "?")))
    model_info["layers"] = n_layers - 1
    model_info["hidden"] = int(hidden_layers[0].shape[1])
    model_info["snapshots"] = n_layers

    result: dict[str, Any] = {
        "runId": base["run_id"],
        "source": base["source"],
        "preview": bool(base.get("preview", False)),
        "model": model_info,
        "prompt": base["prompt"],
        "displayPrompt": base.get("display_prompt", base["prompt"]),
        "effectivePrompt": base.get("effective_prompt", base["prompt"]),
        "tokens": [{"text": t, "raw": t} for t in tokens],
        "seed": int(seed),
        "reduction": reduction,
        "truncated": bool(base.get("truncated", False)),
        "geometry": geometry_payload,
        "layers": layers_payload,
        "research": research,
        "nextToken": base.get("next_token"),
        "notes": base.get("notes", []),
        "elapsedMs": int(round((time.perf_counter() - started) * 1000)),
    }
    return result


def analyze_synthetic(prompt: str, seed: int, reduction: str, started: float, preview: bool) -> dict[str, Any]:
    _log(f"Synthetischer Kontrollfall: erzeuge Embeddings deterministisch aus Seed {seed} und Prompt …")
    _set_progress("synthetic", "Erzeuge synthetische Embeddings aus Seed und Prompt …", 0.22)
    tokens = synthetic_tokens(prompt, seed)
    effective = " ".join(tokens)
    hidden = synthetic_hidden(tokens, seed)
    model = dict(SYNTHETIC_MODEL)
    run_id = hashlib.sha1(f"synthetic|{prompt}|{seed}|{time.time_ns()}".encode()).hexdigest()[:12]
    base = {
        "run_id": run_id,
        "source": "synthetic",
        "preview": preview,
        "model": model,
        "prompt": prompt,
        "display_prompt": prompt,
        "effective_prompt": effective,
        "truncated": False,
        "logit_lens": None,
        "next_token": None,
        "notes": [
            "Synthetischer Kontrollfall: Embeddings entstehen deterministisch aus Seed und Prompt – keine LLM-Aktivierungen.",
            "Gut als Nullvergleich: So sieht eine bewusst gebaute, flügelartige Mannigfaltigkeit aus.",
        ],
    }
    run = _assemble_run(base, hidden, tokens, reduction, seed, started)
    _LAST_RUN.update(
        {
            "run_id": run_id,
            "base": base,
            "hidden_layers": hidden,
            "tokens": tokens,
        }
    )
    return run


# ---------------------------------------------------------------------------
# Real transformer backend: PyTorch + Transformers
# ---------------------------------------------------------------------------


_MODEL_STATE: dict[str, Any] = {"id": None, "backend": None, "model": None, "tokenizer": None, "config": None}
_MODEL_LOCK = threading.Lock()
_LAST_RUN: dict[str, Any] = {}


def _final_norm(model: Any) -> Any:
    paths = [
        "transformer.ln_f",
        "gpt_neox.final_layer_norm",
        "model.decoder.final_layer_norm",
        "model.norm",
        "transformer.norm",
        "final_layer_norm",
        "model.final_layernorm",
        "norm",
    ]
    for path in paths:
        obj = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and obj is not None:
            return obj
    return None


def _entropy_top1(logits: np.ndarray) -> tuple[float, float]:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z)
    exp = np.exp(z)
    total = float(np.sum(exp))
    if not math.isfinite(total) or total <= 0:
        return float("nan"), float("nan")
    p = exp / total
    entropy = float(-np.sum(p * np.log(np.maximum(p, 1e-300))))
    return entropy, float(np.max(p))


def _logit_lens_torch(model: Any, tokenizer: Any, hidden_states: list[Any], final_logits: Any, torch_mod: Any) -> dict[str, Any] | None:
    try:
        lm_head = getattr(model, "lm_head", None)
        norm = _final_norm(model)
        if lm_head is None or norm is None:
            return None
        entropies: list[float | None] = []
        tops: list[float | None] = []
        with torch_mod.inference_mode():
            for h in hidden_states[:-1]:
                last = h[:, -1, :]
                z = lm_head(norm(last)).float()[0].detach().cpu().numpy()
                e, t = _entropy_top1(z)
                entropies.append(_round_float(e, 4))
                tops.append(_round_float(t, 5))
            z_final = final_logits[0, -1].float().detach().cpu().numpy()
            e, t = _entropy_top1(z_final)
            entropies.append(_round_float(e, 4))
            tops.append(_round_float(t, 5))
        return {"entropy": entropies, "top1": tops}
    except Exception:
        return None


def _next_token_from_logits(logits: np.ndarray, tokenizer: Any) -> dict[str, Any] | None:
    try:
        z = np.asarray(logits, dtype=np.float64)
        z = z - np.max(z)
        exp = np.exp(z)
        p = exp / np.sum(exp)
        entropy = float(-np.sum(p * np.log(np.maximum(p, 1e-300))))
        top_idx = np.argsort(-p)[:5]
        items = []
        for idx in top_idx:
            text = tokenizer.decode([int(idx)], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            text = text.replace("\n", "↵").strip()
            if not text:
                text = "␣"
            items.append({"token": text, "p": _round_float(float(p[int(idx)]), 5)})
        return {
            "entropy": _round_float(entropy, 4),
            "top1": _round_float(float(p[int(top_idx[0])]), 5),
            "top": items,
        }
    except Exception:
        return None


def _decode_token_label(tokenizer: Any, token_id: int) -> str:
    try:
        raw = tokenizer.decode([int(token_id)], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    except Exception:
        raw = str(token_id)
    raw = raw.replace("\n", "↵").replace("\t", "⇥")
    label = raw.strip()
    if not label:
        label = "␣"
    return label[:24]


def _load_torch_model(model_id: str) -> tuple[Any, Any, dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    threads = int(os.environ.get("MANTA_THREADS", max(1, min(4, os.cpu_count() or 1))))
    torch.set_num_threads(threads)
    _log(f"PyTorch {torch.__version__} · {threads} CPU-Threads · lade Tokenizer '{model_id}' …")
    _set_progress("tokenizer", f"Lade Tokenizer von {model_id} …", 0.12)
    t_tok = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    try:
        vocab_size = len(tokenizer)
    except Exception:
        vocab_size = 0
    _log(f"  Tokenizer bereit ({time.perf_counter() - t_tok:.2f}s) · Vokabular {vocab_size:,}")
    _log(f"  Lade Modellgewichte '{model_id}' … (falls nicht im Cache: Download von Hugging Face nach {_hf_cache_dir()})")
    _set_progress("weights", f"Lade Modellgewichte von {model_id} … (erster Lauf lädt ggf. Hunderte MB)", 0.20)
    t_model = time.perf_counter()
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(model_id)
    try:
        model = model.float()
    except Exception:
        pass
    model.eval()
    try:
        n_params = sum(p.numel() for p in model.parameters())
    except Exception:
        n_params = 0
    cfg = getattr(model, "config", None)
    info: dict[str, Any] = {}
    for key in ("n_layer", "num_hidden_layers"):
        if cfg is not None and hasattr(cfg, key):
            info["layers"] = int(getattr(cfg, key))
            break
    for key in ("n_embd", "hidden_size"):
        if cfg is not None and hasattr(cfg, key):
            info["hidden"] = int(getattr(cfg, key))
            break
    _log(
        f"  Modell bereit ({time.perf_counter() - t_model:.2f}s) · "
        f"{info.get('layers', '?')} Schichten · {info.get('hidden', '?')}d · "
        f"{n_params / 1e6:.1f}M Parameter · Gerät CPU"
    )
    _set_progress("loaded", f"Modell bereit · {info.get('layers', '?')} Schichten · {info.get('hidden', '?')}d · starte Forward-Pass …", 0.42)
    return model, tokenizer, info


def _tokenize_torch(tokenizer: Any, prompt: str, torch_mod: Any) -> tuple[list[int], list[str], bool]:
    ids_all = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if isinstance(ids_all, list) and ids_all and isinstance(ids_all[0], list):
        ids_all = ids_all[0]
    ids = [int(i) for i in ids_all][:MAX_TOKENS]
    truncated = len(ids_all) > MAX_TOKENS
    if not ids:
        raise UserError("Die Eingabe ergab keine Tokens. Bitte einen Satz mit Wörtern eingeben.")
    tokens = [_decode_token_label(tokenizer, i) for i in ids]
    return ids, tokens, truncated


def _analyze_torch(model_id: str, prompt: str, seed: int, reduction: str, started: float, preview: bool) -> dict[str, Any]:
    import torch

    model, tokenizer, config_info = _MODEL_STATE["model"], _MODEL_STATE["tokenizer"], _MODEL_STATE["config"]
    ids, tokens, truncated = _tokenize_torch(tokenizer, prompt, torch)
    if len(ids) < MIN_TOKENS:
        raise UserError(
            f"Der Satz ergibt mit {model_id} nur {len(ids)} Tokens. Bitte mindestens {MIN_TOKENS} Tokens eingeben."
        )
    _log(f"Tokens ({len(tokens)}): " + " · ".join(tokens)[:220])
    _log(f"Forward-Pass: {len(ids)} Tokens durch {model_id} auf CPU …")
    _set_progress("forward", f"Forward-Pass: {len(ids)} Tokens durch {model_id} …", 0.50)
    input_ids = torch.tensor([ids], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    t_fwd = time.perf_counter()
    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
    hidden_tensors = list(outputs.hidden_states)
    hidden_layers = [h[0].detach().float().cpu().numpy().astype(np.float64) for h in hidden_tensors]
    final_logits = outputs.logits
    logit_lens = _logit_lens_torch(model, tokenizer, hidden_tensors, final_logits, torch)
    next_token = _next_token_from_logits(final_logits[0, -1].float().detach().cpu().numpy(), tokenizer)
    _log(
        f"  Forward fertig ({time.perf_counter() - t_fwd:.2f}s) · {len(hidden_layers)} Hidden-State-Snapshots · "
        f"{hidden_layers[0].shape[1]}d · Logit-Lens {'verfügbar' if logit_lens else 'nicht verfügbar'}"
    )
    _set_progress("forward", f"Hidden States gesammelt · {len(hidden_layers)} Snapshots · berechne Logit-Lens …", 0.66)

    preset = next((m for m in MODEL_PRESETS if m["id"] == model_id), None)
    label = preset["label"] if preset else model_id.split("/")[-1]
    model_info = {
        "id": model_id,
        "name": label,
        "params": preset["params"] if preset else "?",
        "layers": config_info.get("layers", len(hidden_layers) - 1),
        "hidden": config_info.get("hidden", hidden_layers[0].shape[1]),
        "source": "hf",
        "backend": "torch",
    }
    notes = []
    if truncated:
        notes.append(f"Auf {MAX_TOKENS} Tokens gekürzt – die ersten {MAX_TOKENS} Tokens werden gezeigt.")
    notes.append("Hidden States: alle Token-Positionen, inklusive Embedding- und finalem Snapshot.")
    run_id = hashlib.sha1(f"{model_id}|{prompt}|{seed}|{time.time_ns()}".encode()).hexdigest()[:12]
    base = {
        "run_id": run_id,
        "source": "llm",
        "preview": preview,
        "model": model_info,
        "prompt": prompt,
        "display_prompt": prompt,
        "effective_prompt": prompt,
        "truncated": truncated,
        "logit_lens": logit_lens,
        "next_token": next_token,
        "notes": notes,
    }
    run = _assemble_run(base, hidden_layers, tokens, reduction, seed, started)
    _LAST_RUN.clear()
    _LAST_RUN.update({"run_id": run_id, "base": base, "hidden_layers": hidden_layers, "tokens": tokens})
    return run


# ---------------------------------------------------------------------------
# Optional pure-NumPy GPT-2 engine (useful when PyTorch is unavailable)
# ---------------------------------------------------------------------------


def _load_torch_bin_state_dict(path: str) -> dict[str, np.ndarray]:
    import collections
    import pickle
    import zipfile

    dtypes = {
        "FloatStorage": np.float32,
        "HalfStorage": np.float16,
        "BFloat16Storage": np.float32,
        "DoubleStorage": np.float64,
        "LongStorage": np.int64,
        "IntStorage": np.int32,
        "ShortStorage": np.int16,
        "CharStorage": np.int8,
        "ByteStorage": np.uint8,
        "BoolStorage": np.bool_,
    }
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        pkl_name = next((n for n in names if n.endswith("/data.pkl") or n == "data.pkl"), None)
        if pkl_name is None:
            raise UserError("pytorch_model.bin enthält keine data.pkl – bitte Modell mit safetensors verwenden.")
        prefix = pkl_name.rsplit("/", 1)[0] if "/" in pkl_name else ""

        class TorchUnpickler(pickle.Unpickler):
            def __init__(self, file_obj):
                super().__init__(file_obj)
                self.cache: dict[str, np.ndarray] = {}

            def find_class(self, module, name):
                if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                    return self._rebuild
                if module == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                if module == "torch" and name.endswith("Storage"):
                    return type(name, (object,), {})
                raise pickle.UnpicklingError(f"Nicht unterstütztes Objekt im Checkpoint: {module}.{name}")

            def persistent_load(self, pid):
                if not (isinstance(pid, tuple) and pid and pid[0] == "storage"):
                    raise pickle.UnpicklingError("Unerwarteter Storage-Verweis im Checkpoint.")
                _, storage_type, key, _location, numel = pid
                type_name = storage_type if isinstance(storage_type, str) else storage_type.__name__
                if type_name == "BFloat16Storage":
                    raw = zf.read(f"{prefix}/data/{key}" if prefix else f"data/{key}")
                    u16 = np.frombuffer(raw, dtype=np.dtype("<u2"), count=int(numel))
                    return (u16.astype(np.uint32) << 16).view(np.float32)
                dtype = dtypes.get(type_name)
                if dtype is None:
                    raise UserError(f"Nicht unterstützter Storage-Typ im Checkpoint: {type_name}")
                if key not in self.cache:
                    entry = f"{prefix}/data/{key}" if prefix else f"data/{key}"
                    self.cache[key] = np.frombuffer(zf.read(entry), dtype=np.dtype(dtype).newbyteorder("<"), count=int(numel))
                return self.cache[key]

            def _rebuild(self, storage, storage_offset, size, stride, *_rest):
                offset = int(storage_offset)
                shape = tuple(int(v) for v in size)
                if not shape:
                    return np.asarray(storage[offset]).copy()
                arr = storage[offset:]
                strides = tuple(int(st) * arr.strides[0] for st in stride)
                view = np.lib.stride_tricks.as_strided(arr, shape=shape, strides=strides)
                return np.ascontiguousarray(view).copy()

        with zf.open(pkl_name) as fh:
            state = TorchUnpickler(fh).load()
    return {str(k): np.asarray(v) for k, v in state.items()}


class NumpyGPT2:
    def __init__(self, model_id: str):
        from huggingface_hub import hf_hub_download
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer

        t_start = time.perf_counter()
        _log(f"NumPy-GPT-2-Fallback · lade Dateien für '{model_id}' · Cache: {_hf_cache_dir()}")

        def fetch(name: str) -> str:
            _log(f"  Hugging Face: {model_id}/{name} …")
            if name == "config.json":
                _set_progress("weights", f"Lade Konfiguration von {model_id} …", 0.10)
            elif name == "tokenizer.json":
                _set_progress("weights", f"Lade Tokenizer von {model_id} …", 0.14)
            else:
                _set_progress("weights", f"Lade Modellgewichte von {model_id} … ({name}, erster Lauf ggf. Download)", 0.24)
            t_f = time.perf_counter()
            try:
                path = hf_hub_download(repo_id=model_id, filename=name, local_files_only=True)
            except Exception:
                path = hf_hub_download(repo_id=model_id, filename=name)
            try:
                size = os.path.getsize(path)
                size_text = f"{size / 1e6:.1f} MB"
            except OSError:
                size_text = "?"
            _log(f"    → {Path(path).name} ({size_text}, {time.perf_counter() - t_f:.2f}s)")
            _log(f"    Pfad: {path}", verbose_only=True)
            return path

        cfg_path = fetch("config.json")
        self.config = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        self.model_type = self.config.get("model_type")
        if self.model_type != "gpt2":
            raise UserError(
                f"Der NumPy-Fallback unterstützt nur GPT-2-Familien ({model_id} ist {self.model_type}). "
                "Bitte mit PyTorch/uv starten."
            )
        tok_candidates = ["tokenizer.json"]
        tok_path = None
        for name in tok_candidates:
            try:
                tok_path = fetch(name)
                break
            except Exception:
                continue
        if tok_path is None:
            raise UserError("Für den NumPy-Fallback wird tokenizer.json benötigt (z. B. distilgpt2/gpt2).")
        loaded_tokenizer = Tokenizer.from_file(tok_path)
        if hasattr(loaded_tokenizer, "compile"):
            try:
                loaded_tokenizer = loaded_tokenizer.compile()
            except Exception:
                pass
        self.tokenizer = loaded_tokenizer
        weights_path = fetch("model.safetensors")
        raw_weights = load_file(weights_path)
        if "transformer.wte.weight" not in raw_weights and "wte.weight" in raw_weights:
            raw_weights = {
                (k if k.startswith("lm_head.") else "transformer." + k): v for k, v in raw_weights.items()
            }
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in raw_weights.items()}
        self.n_layer = int(self.config["n_layer"])
        self.n_embd = int(self.config["n_embd"])
        self.n_head = int(self.config["n_head"])
        self.head_dim = self.n_embd // self.n_head
        self.eps = float(self.config.get("layer_norm_epsilon", 1e-5))
        self.vocab_size = int(self.config.get("vocab_size", 50257))
        self.wte = self.w["transformer.wte.weight"]
        self.wpe = self.w["transformer.wpe.weight"]
        lm = self.w.get("lm_head.weight")
        self.lm_head = lm if lm is not None else self.wte
        self.lm_bias = self.w.get("lm_head.bias")
        self._ln_f = (self.w.get("transformer.ln_f.weight"), self.w.get("transformer.ln_f.bias"))
        n_params = sum(int(v.size) for v in self.w.values())
        _log(
            f"  NumPy-GPT-2 bereit ({time.perf_counter() - t_start:.2f}s) · "
            f"{self.n_layer} Schichten · {self.n_embd}d · {self.n_head} Heads · {n_params / 1e6:.1f}M Parameter"
        )
        _set_progress("loaded", f"Modell bereit · {self.n_layer} Schichten · {self.n_embd}d · starte Forward-Pass …", 0.42)

    def _ln(self, x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        return (x - mean) / np.sqrt(var + self.eps) * w + b

    def _gelu_new(self, x: np.ndarray) -> np.ndarray:
        return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x**3)))

    def encode(self, prompt: str) -> tuple[list[int], list[str], bool]:
        enc = self.tokenizer.encode(prompt, add_special_tokens=False)
        ids_all = list(enc.ids)
        truncated = len(ids_all) > MAX_TOKENS
        ids = ids_all[:MAX_TOKENS]
        if not ids:
            raise UserError("Die Eingabe ergab keine Tokens. Bitte einen Satz mit Wörtern eingeben.")
        tokens = []
        for tid in ids:
            text = self.tokenizer.decode([int(tid)], skip_special_tokens=False)
            text = text.replace("\n", "↵").replace("\t", "⇥").strip() or "␣"
            tokens.append(text[:24])
        return ids, tokens, truncated

    def forward(self, ids: list[int]) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray]]:
        n = len(ids)
        idx = np.asarray(ids, dtype=np.int64)
        x = self.wte[idx].astype(np.float32) + self.wpe[:n].astype(np.float32)
        hidden_states = [x.copy()]
        mask = np.triu(np.ones((n, n), dtype=bool), 1)
        for layer in range(self.n_layer):
            p = f"transformer.h.{layer}."
            h = x
            a = self._ln(h, self.w[p + "ln_1.weight"], self.w[p + "ln_1.bias"])
            qkv = a @ self.w[p + "attn.c_attn.weight"] + self.w[p + "attn.c_attn.bias"]
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(n, self.n_head, self.head_dim).transpose(1, 0, 2)
            k = k.reshape(n, self.n_head, self.head_dim).transpose(1, 0, 2)
            v = v.reshape(n, self.n_head, self.head_dim).transpose(1, 0, 2)
            scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(self.head_dim)
            scores[:, mask] = -np.inf
            scores = scores - scores.max(axis=-1, keepdims=True)
            weights = np.exp(scores)
            weights = weights / weights.sum(axis=-1, keepdims=True)
            y = (weights @ v).transpose(1, 0, 2).reshape(n, self.n_embd)
            x = h + (y @ self.w[p + "attn.c_proj.weight"] + self.w[p + "attn.c_proj.bias"])
            h2 = x
            m = self._ln(x, self.w[p + "ln_2.weight"], self.w[p + "ln_2.bias"])
            m = self._gelu_new(m @ self.w[p + "mlp.c_fc.weight"] + self.w[p + "mlp.c_fc.bias"])
            x = h2 + (m @ self.w[p + "mlp.c_proj.weight"] + self.w[p + "mlp.c_proj.bias"])
            if layer < self.n_layer - 1:
                hidden_states.append(x.copy())
        final = self._ln(x, self._ln_f[0], self._ln_f[1])
        hidden_states.append(final.copy())
        logits_last = final[-1] @ self.lm_head.T
        if self.lm_bias is not None:
            logits_last = logits_last + self.lm_bias
        logit_lens_hidden = []
        for h in hidden_states[:-1]:
            z = self._ln(h[-1], self._ln_f[0], self._ln_f[1]) @ self.lm_head.T
            if self.lm_bias is not None:
                z = z + self.lm_bias
            logit_lens_hidden.append(z)
        return hidden_states, logits_last, logit_lens_hidden


class NumpyGPTNeo:
    def __init__(self, model_id: str):
        from huggingface_hub import hf_hub_download
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer

        t_start = time.perf_counter()
        _log(f"NumPy-GPT-Neo-Fallback · lade Dateien für '{model_id}' · Cache: {_hf_cache_dir()}")

        def fetch(name: str) -> str:
            _log(f"  Hugging Face: {model_id}/{name} …")
            if name == "config.json":
                _set_progress("weights", f"Lade Konfiguration von {model_id} …", 0.10)
            elif name == "tokenizer.json":
                _set_progress("weights", f"Lade Tokenizer von {model_id} …", 0.14)
            else:
                _set_progress("weights", f"Lade Modellgewichte von {model_id} … ({name}, erster Lauf ggf. Download)", 0.24)
            t_f = time.perf_counter()
            try:
                path = hf_hub_download(repo_id=model_id, filename=name, local_files_only=True)
            except Exception:
                path = hf_hub_download(repo_id=model_id, filename=name)
            try:
                size_text = f"{os.path.getsize(path) / 1e6:.1f} MB"
            except OSError:
                size_text = "?"
            _log(f"    → {Path(path).name} ({size_text}, {time.perf_counter() - t_f:.2f}s)")
            _log(f"    Pfad: {path}", verbose_only=True)
            return path

        cfg_path = fetch("config.json")
        config = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        if config.get("model_type") != "gpt_neo":
            raise UserError(
                f"Der NumPy-GPT-Neo-Fallback unterstützt nur GPT-Neo ({model_id} ist {config.get('model_type')})."
            )
        tok_path = fetch("tokenizer.json")
        loaded_tokenizer = Tokenizer.from_file(tok_path)
        if hasattr(loaded_tokenizer, "compile"):
            try:
                loaded_tokenizer = loaded_tokenizer.compile()
            except Exception:
                pass
        self.tokenizer = loaded_tokenizer

        raw_weights = None
        weights_source = None
        try:
            weights_path = fetch("model.safetensors")
            raw_weights = load_file(weights_path)
            weights_source = "model.safetensors"
        except Exception as exc:
            _log(f"  model.safetensors nicht nutzbar ({type(exc).__name__}) – versuche pytorch_model.bin …")
            weights_path = fetch("pytorch_model.bin")
            raw_weights = _load_torch_bin_state_dict(weights_path)
            weights_source = "pytorch_model.bin"
        if "transformer.wte.weight" not in raw_weights and "wte.weight" in raw_weights:
            raw_weights = {
                (k if k.startswith("lm_head.") else "transformer." + k): v for k, v in raw_weights.items()
            }
        self.w = {
            k: np.asarray(v, dtype=np.float32)
            for k, v in raw_weights.items()
            if not k.endswith("attn.attention.bias") and not k.endswith("attn.attention.masked_bias")
        }

        self.config = config
        self.model_type = "gpt_neo"
        self.n_layer = int(config["num_layers"])
        self.n_embd = int(config["hidden_size"])
        self.n_head = int(config["num_heads"])
        self.head_dim = self.n_embd // self.n_head
        self.eps = float(config.get("layer_norm_epsilon", 1e-5))
        self.vocab_size = int(config.get("vocab_size", 50257))
        self.window = int(config.get("window_size", 256) or 256)
        attention_types = config.get("attention_types") or [[["global"], self.n_layer]]
        layer_types: list[str] = []
        for pattern, count in attention_types:
            for _ in range(int(count)):
                layer_types.extend(str(x) for x in pattern)
        self.layer_types = (layer_types + ["global"] * self.n_layer)[: self.n_layer]
        self.wte = self.w["transformer.wte.weight"]
        self.wpe = self.w["transformer.wpe.weight"]
        lm = self.w.get("lm_head.weight")
        self.lm_head = lm if lm is not None else self.wte
        self.lm_bias = self.w.get("lm_head.bias")
        self._ln_f = (self.w["transformer.ln_f.weight"], self.w["transformer.ln_f.bias"])
        n_params = sum(int(v.size) for v in self.w.values())
        _log(
            f"  NumPy-GPT-Neo bereit ({time.perf_counter() - t_start:.2f}s) · {weights_source} · "
            f"{self.n_layer} Schichten · {self.n_embd}d · {self.n_head} Heads · {n_params / 1e6:.1f}M Parameter"
        )
        _set_progress("loaded", f"Modell bereit · {self.n_layer} Schichten · {self.n_embd}d · starte Forward-Pass …", 0.42)

    def _ln(self, x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        return (x - mean) / np.sqrt(var + self.eps) * w + b

    def _gelu_new(self, x: np.ndarray) -> np.ndarray:
        return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x**3)))

    def encode(self, prompt: str) -> tuple[list[int], list[str], bool]:
        enc = self.tokenizer.encode(prompt, add_special_tokens=False)
        ids_all = list(enc.ids)
        truncated = len(ids_all) > MAX_TOKENS
        ids = ids_all[:MAX_TOKENS]
        if not ids:
            raise UserError("Die Eingabe ergab keine Tokens. Bitte einen Satz mit Wörtern eingeben.")
        tokens = []
        for tid in ids:
            text = self.tokenizer.decode([int(tid)], skip_special_tokens=False)
            text = text.replace("\n", "↵").replace("\t", "⇥").strip() or "␣"
            tokens.append(text[:24])
        return ids, tokens, truncated

    def forward(self, ids: list[int]) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray]]:
        n = len(ids)
        idx = np.asarray(ids, dtype=np.int64)
        x = self.wte[idx].astype(np.float32) + self.wpe[:n].astype(np.float32)
        hidden_states = [x.copy()]
        causal = np.triu(np.ones((n, n), dtype=bool), 1)
        positions = np.arange(n)
        too_far = positions[None, :] < (positions[:, None] - (self.window - 1))
        for layer in range(self.n_layer):
            p = f"transformer.h.{layer}."
            h = x
            a = self._ln(h, self.w[p + "ln_1.weight"], self.w[p + "ln_1.bias"])
            qa = p + "attn.attention."
            q = a @ self.w[qa + "q_proj.weight"].T
            k = a @ self.w[qa + "k_proj.weight"].T
            v = a @ self.w[qa + "v_proj.weight"].T
            if qa + "q_proj.bias" in self.w:
                q = q + self.w[qa + "q_proj.bias"]
                k = k + self.w[qa + "k_proj.bias"]
                v = v + self.w[qa + "v_proj.bias"]
            q = q.reshape(n, self.n_head, self.head_dim).transpose(1, 0, 2)
            k = k.reshape(n, self.n_head, self.head_dim).transpose(1, 0, 2)
            v = v.reshape(n, self.n_head, self.head_dim).transpose(1, 0, 2)
            scores = q @ k.transpose(0, 2, 1)
            mask = causal if self.layer_types[layer] == "global" else (causal | too_far)
            scores[:, mask] = -np.inf
            scores = scores - scores.max(axis=-1, keepdims=True)
            weights = np.exp(scores)
            weights = weights / weights.sum(axis=-1, keepdims=True)
            y = (weights @ v).transpose(1, 0, 2).reshape(n, self.n_embd)
            x = h + (y @ self.w[qa + "out_proj.weight"].T + self.w[qa + "out_proj.bias"])
            h2 = x
            m = self._ln(x, self.w[p + "ln_2.weight"], self.w[p + "ln_2.bias"])
            m = self._gelu_new(m @ self.w[p + "mlp.c_fc.weight"].T + self.w[p + "mlp.c_fc.bias"])
            x = h2 + (m @ self.w[p + "mlp.c_proj.weight"].T + self.w[p + "mlp.c_proj.bias"])
            if layer < self.n_layer - 1:
                hidden_states.append(x.copy())
        final = self._ln(x, self._ln_f[0], self._ln_f[1])
        hidden_states.append(final.copy())
        logits_last = final[-1] @ self.lm_head.T
        if self.lm_bias is not None:
            logits_last = logits_last + self.lm_bias
        logit_lens_hidden = []
        for h in hidden_states[:-1]:
            z = self._ln(h[-1], self._ln_f[0], self._ln_f[1]) @ self.lm_head.T
            if self.lm_bias is not None:
                z = z + self.lm_bias
            logit_lens_hidden.append(z)
        return hidden_states, logits_last, logit_lens_hidden


def _analyze_numpy_gpt2(model_id: str, prompt: str, seed: int, reduction: str, started: float, preview: bool) -> dict[str, Any]:
    engine: Any = _MODEL_STATE["model"]
    backend = _MODEL_STATE.get("backend") or "numpy-gpt2"
    engine_label = "NumPy-GPT-Neo" if backend == "numpy-gptneo" else "NumPy-GPT-2"
    ids, tokens, truncated = engine.encode(prompt)
    if len(ids) < MIN_TOKENS:
        raise UserError(
            f"Der Satz ergibt mit {model_id} nur {len(ids)} Tokens. Bitte mindestens {MIN_TOKENS} Tokens eingeben."
        )
    _log(f"Tokens ({len(tokens)}): " + " · ".join(tokens)[:220])
    _log(f"Forward-Pass: {len(ids)} Tokens durch {model_id} ({engine_label}, CPU) …")
    _set_progress("forward", f"Forward-Pass: {len(ids)} Tokens durch {model_id} …", 0.50)
    t_fwd = time.perf_counter()
    hidden_states, logits, lens_logits = engine.forward(ids)
    hidden_layers = [h.astype(np.float64) for h in hidden_states]
    _log(
        f"  Forward fertig ({time.perf_counter() - t_fwd:.2f}s) · {len(hidden_layers)} Hidden-State-Snapshots · "
        f"{hidden_layers[0].shape[1]}d"
    )
    _set_progress("forward", f"Hidden States gesammelt · {len(hidden_layers)} Snapshots · berechne Logit-Lens …", 0.66)
    lens_entropy: list[float | None] = []
    lens_top1: list[float | None] = []
    for z in lens_logits:
        e, t = _entropy_top1(z)
        lens_entropy.append(_round_float(e, 4))
        lens_top1.append(_round_float(t, 5))
    e, t = _entropy_top1(logits)
    lens_entropy.append(_round_float(e, 4))
    lens_top1.append(_round_float(t, 5))
    z = logits
    z = z - np.max(z)
    p = np.exp(z) / np.sum(np.exp(z))
    top_idx = np.argsort(-p)[:5]
    top = []
    for idx in top_idx:
        text = engine.tokenizer.decode([int(idx)], skip_special_tokens=False).strip() or "␣"
        top.append({"token": text, "p": _round_float(float(p[int(idx)]), 5)})
    next_token = {
        "entropy": _round_float(float(-np.sum(p * np.log(np.maximum(p, 1e-300)))), 4),
        "top1": _round_float(float(p[int(top_idx[0])]), 5),
        "top": top,
    }
    _log(f"  Logit-Lens: verfügbar · Top-1 nächstes Token: {top[0]['token']!r} ({top[0]['p'] * 100:.1f} %)")
    preset = next((m for m in MODEL_PRESETS if m["id"] == model_id), None)
    label = preset["label"] if preset else model_id.split("/")[-1]
    model_info = {
        "id": model_id,
        "name": label,
        "params": preset["params"] if preset else "?",
        "layers": engine.n_layer,
        "hidden": engine.n_embd,
        "source": "hf",
        "backend": backend,
    }
    notes = [f"{engine_label}-Fallback aktiv (kein PyTorch): dieselbe Forward-Pass-Architektur, in NumPy nachgebaut."]
    if truncated:
        notes.append(f"Auf {MAX_TOKENS} Tokens gekürzt – die ersten {MAX_TOKENS} Tokens werden gezeigt.")
    run_id = hashlib.sha1(f"{model_id}|{prompt}|{seed}|{time.time_ns()}".encode()).hexdigest()[:12]
    base = {
        "run_id": run_id,
        "source": "llm",
        "preview": preview,
        "model": model_info,
        "prompt": prompt,
        "display_prompt": prompt,
        "effective_prompt": prompt,
        "truncated": truncated,
        "logit_lens": {"entropy": lens_entropy, "top1": lens_top1},
        "next_token": next_token,
        "notes": notes,
    }
    run = _assemble_run(base, hidden_layers, tokens, reduction, seed, started)
    _LAST_RUN.clear()
    _LAST_RUN.update({"run_id": run_id, "base": base, "hidden_layers": hidden_layers, "tokens": tokens})
    return run


def _numpy_fallback_available() -> bool:
    return all(
        importlib.util.find_spec(m) is not None for m in ("huggingface_hub", "safetensors", "tokenizers")
    )


def _analyze_model(model_id: str, prompt: str, seed: int, reduction: str, started: float, preview: bool) -> dict[str, Any]:
    preset_ids = {m["id"] for m in MODEL_PRESETS}
    if model_id not in preset_ids:
        raise UserError(f"Unbekanntes Modell: {model_id}")
    _set_progress("model", f"Bereite {model_id} vor …", 0.08)
    force_numpy = os.environ.get("MANTA_NUMPY_GPT2") == "1"
    has_torch = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None
    gpt2_family = model_id in {"gpt2", "distilgpt2"} or model_id.startswith("gpt2")
    neo_family = model_id in NEO_MODELS or "TinyStories" in model_id
    numpy_supported = gpt2_family or neo_family
    if force_numpy and not numpy_supported:
        raise UserError(
            f"Der NumPy-Fallback unterstützt nur GPT-2-Familie und TinyStories/GPT-Neo ({model_id} nicht). "
            "Bitte mit PyTorch/uv starten."
        )
    if force_numpy or (not has_torch and numpy_supported and _numpy_fallback_available()):
        backend_name = "numpy-gptneo" if neo_family else "numpy-gpt2"
        engine_id = f"numpy:{model_id}"
        if _MODEL_STATE.get("backend") != backend_name or _MODEL_STATE.get("id") != engine_id:
            _MODEL_STATE.update({"id": engine_id, "backend": backend_name, "model": None, "tokenizer": None, "config": None})
            gc.collect()
            engine = NumpyGPTNeo(model_id) if neo_family else NumpyGPT2(model_id)
            _MODEL_STATE["model"] = engine
        return _analyze_numpy_gpt2(model_id, prompt, seed, reduction, started, preview)
    if not has_torch:
        raise UserError(
            "PyTorch/Transformers sind nicht verfügbar. Starte das Skript mit `uv run manta_manifold.py` "
            "oder nutze den synthetischen Kontrollfall. Für GPT-2-Modelle und TinyStories (GPT-Neo) gibt es "
            "den NumPy-Fallback (MANTA_NUMPY_GPT2=1)."
        )
    if _MODEL_STATE.get("backend") != "torch" or _MODEL_STATE.get("id") != model_id:
        _MODEL_STATE.update({"id": model_id, "backend": "torch", "model": None, "tokenizer": None, "config": None})
        gc.collect()
        model, tokenizer, info = _load_torch_model(model_id)
        _MODEL_STATE.update({"model": model, "tokenizer": tokenizer, "config": info})
    return _analyze_torch(model_id, prompt, seed, reduction, started, preview)


# ---------------------------------------------------------------------------
# Request handling
# ---------------------------------------------------------------------------


def _sanitize_seed(value: Any) -> int:
    try:
        seed = int(value)
    except (TypeError, ValueError):
        seed = DEFAULT_SEED
    return seed % (2**31 - 1)


def analyze_request(payload: dict[str, Any], allow_models: bool = True) -> dict[str, Any]:
    started = time.perf_counter()
    client_id = str(payload.get("clientId") or payload.get("client_id") or "")
    _begin_progress(client_id, "Anfrage empfangen – bereite Modell und Projektion vor …", 0.03)
    try:
        reduction = str(payload.get("reduction") or DEFAULT_REDUCTION)
        if reduction not in {r["id"] for r in REDUCTIONS}:
            raise UserError(f"Unbekannte Projektion: {reduction}")
        seed = _sanitize_seed(payload.get("seed", DEFAULT_SEED))
        prompt = _normalize_prompt(str(payload.get("prompt") or ""))
        if len(prompt) > 1200:
            raise UserError("Der Prompt ist zu lang (maximal 1200 Zeichen).")
        if not prompt:
            prompt = prompt_from_seed(seed)
        preview = bool(payload.get("preview", False))
        model_id = str(payload.get("model") or DEFAULT_MODEL)
        short_prompt = prompt if len(prompt) <= 84 else prompt[:81] + "…"
        _log(f"Anfrage: Modell={model_id} · Projektion={reduction} · Seed={seed} · Prompt={short_prompt!r}")
        if model_id == "synthetic":
            run = analyze_synthetic(prompt, seed, reduction, started, preview)
            _log_run_summary(run)
            return run
        if not allow_models:
            raise UserError(
                "Demo-Modus: Es sind keine Modellgewichte geladen. Starte ohne `--demo`, "
                "um echte Transformer zu analysieren."
            )
        _set_progress("model", "Lade Tokenizer und Modellgewichte …", 0.08)
        with _MODEL_LOCK:
            run = _analyze_model(model_id, prompt, seed, reduction, started, preview)
        _log_run_summary(run)
        return run
    finally:
        _set_progress("done", "Fertig – Geometrie wird übergeben.", 1.0, active=False)


def reproject_request(payload: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    client_id = str(payload.get("clientId") or payload.get("client_id") or "")
    _begin_progress(client_id, "Projektion wird neu berechnet …", 0.12)
    try:
        run_id = str(payload.get("runId") or payload.get("run_id") or "")
        cached = _LAST_RUN
        if not cached or not run_id or cached.get("run_id") != run_id:
            raise UserError("Die zwischengespeicherten Hidden States passen nicht mehr. Bitte neu analysieren.")
        reduction = str(payload.get("reduction") or DEFAULT_REDUCTION)
        if reduction not in {r["id"] for r in REDUCTIONS}:
            raise UserError(f"Unbekannte Projektion: {reduction}")
        seed = _sanitize_seed(payload.get("seed", DEFAULT_SEED))
        base = dict(cached["base"])
        base["preview"] = False
        hidden_layers = cached["hidden_layers"]
        tokens = cached["tokens"]
        _log(f"Reprojektion: {cached['base'].get('model', {}).get('name', '?')} · {reduction} · Seed={seed} (Hidden States aus Cache)")
        with _MODEL_LOCK:
            run = _assemble_run(base, hidden_layers, tokens, reduction, seed, started)
        _log_run_summary(run)
        return run
    finally:
        _set_progress("done", "Fertig – neue Projektion wird übergeben.", 1.0, active=False)


def build_config(demo_mode: bool, numpy_mode: bool) -> dict[str, Any]:
    models = [dict(m, synthetic=False) for m in MODEL_PRESETS]
    models.append(dict(SYNTHETIC_MODEL, synthetic=True))
    return {
        "demoMode": bool(demo_mode),
        "numpyMode": bool(numpy_mode),
        "models": models,
        "reductions": REDUCTIONS,
        "defaults": {
            "model": DEFAULT_MODEL,
            "reduction": DEFAULT_REDUCTION,
            "seed": DEFAULT_SEED,
            "prompt": DEFAULT_PROMPT,
        },
        "prompts": PROMPT_POOL,
        "chips": CURATED_CHIPS,
        "citations": CITATIONS,
        "minTokens": MIN_TOKENS,
        "maxTokens": MAX_TOKENS,
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#03070e">
<title>MANTA — Rips-Manigfaltigkeiten durch Transformer-Schichten</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='14' fill='%23050d16'/%3E%3Cpath d='M32 12C37 20 46 24 58 25 50 30 43 34 38 44 35 50 33 52 32 54 31 52 29 50 26 44 21 34 14 30 6 25 18 24 27 20 32 12Z' fill='none' stroke='%2367f4df' stroke-width='2.4'/%3E%3C/svg%3E">
<style>
:root {
  --bg: #03070e;
  --bg-2: #050d17;
  --ink: #eaf5f8;
  --muted: #92acb8;
  --dim: #607a87;
  --faint: #3d5562;
  --line: rgba(150, 222, 255, 0.13);
  --line-strong: rgba(150, 222, 255, 0.25);
  --glass: rgba(6, 15, 26, 0.76);
  --glass-deep: rgba(3, 9, 16, 0.86);
  --well: rgba(2, 8, 15, 0.58);
  --aqua: #67f4df;
  --sky: #5ec8ff;
  --iris: #938cff;
  --orchid: #c58bff;
  --rose: #ff8fa8;
  --amber: #ffd280;
  --coral: #ff7c8e;
  --sans: "Avenir Next", "Segoe UI", "Helvetica Neue", ui-sans-serif, Arial, sans-serif;
  --serif: "Iowan Old Style", "Palatino Linotype", Palatino, "Book Antiqua", Georgia, ui-serif, serif;
  --mono: "SFMono-Regular", "JetBrains Mono", "IBM Plex Mono", ui-monospace, Menlo, Consolas, monospace;
  --left-w: 326px;
  --right-w: 356px;
  --panel-top: 28px;
  --panel-bottom: 24px;
  --ease: cubic-bezier(0.22, 0.8, 0.22, 1);
}

* {
  box-sizing: border-box;
}

html,
body {
  margin: 0;
  padding: 0;
  height: 100%;
  overflow: hidden;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--sans);
  font-size: 14px;
  line-height: 1.45;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
  text-rendering: optimizeLegibility;
  color-scheme: dark;
}

body {
  position: relative;
}

button,
input,
select,
textarea {
  font: inherit;
  color: inherit;
}

button {
  cursor: pointer;
}

::selection {
  background: rgba(103, 244, 223, 0.25);
  color: #fff;
}

#gl {
  position: fixed;
  inset: 0;
  width: 100vw;
  height: 100vh;
  display: block;
  z-index: 0;
  touch-action: none;
  cursor: grab;
  outline: none;
}

#gl.is-dragging {
  cursor: grabbing;
}

#gl.is-hovering {
  cursor: pointer;
}

.glass {
  background:
    linear-gradient(155deg, rgba(8, 20, 34, 0.81), rgba(3, 10, 18, 0.73));
  -webkit-backdrop-filter: blur(22px) saturate(135%);
  backdrop-filter: blur(22px) saturate(135%);
  border: 1px solid var(--line);
  box-shadow:
    0 26px 70px rgba(0, 0, 0, 0.42),
    0 2px 0 rgba(255, 255, 255, 0.03) inset,
    0 0 0 1px rgba(0, 0, 0, 0.25);
}

.mono {
  font-family: var(--mono);
  font-feature-settings: "ss01" 1, "zero" 0;
}

.dim {
  color: var(--dim);
}

/* ---------------------------------------------------------------- brand */

.brand {
  position: fixed;
  top: 22px;
  left: 26px;
  z-index: 6;
  display: flex;
  align-items: center;
  gap: 12px;
  pointer-events: none;
  user-select: none;
}

.brand-mark {
  width: 42px;
  height: 42px;
  flex: 0 0 42px;
  filter: drop-shadow(0 0 12px rgba(103, 244, 223, 0.22));
}

.brand-text h1 {
  margin: 0;
  font-family: var(--sans);
  font-weight: 560;
  font-size: 17px;
  letter-spacing: 0.33em;
  line-height: 1;
  color: #f2fbfd;
}

.brand-tagline {
  margin: 6px 0 0;
  font-family: var(--serif);
  font-style: italic;
  font-size: 12.5px;
  letter-spacing: 0.015em;
  color: rgba(170, 204, 216, 0.72);
}

.drawer-toggles {
  display: none;
  position: fixed;
  top: 20px;
  right: 16px;
  z-index: 20;
  gap: 8px;
}

.drawer-btn {
  border-radius: 999px;
  padding: 9px 13px;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  background: rgba(6, 15, 26, 0.78);
}

.drawer-btn.is-active {
  color: #041118;
  background: linear-gradient(100deg, var(--aqua), var(--iris));
  border-color: transparent;
}

/* ------------------------------------------------------------- stage head */

.stage-head {
  position: fixed;
  top: 30px;
  left: calc(50% - 14px);
  transform: translateX(-50%);
  z-index: 6;
  width: min(540px, calc(100vw - var(--left-w) - var(--right-w) - 96px));
  text-align: center;
  pointer-events: none;
  user-select: none;
  isolation: isolate;
}

.stage-head::before {
  content: "";
  position: absolute;
  z-index: -1;
  left: 50%;
  top: 50%;
  width: min(620px, 126%);
  height: 158px;
  transform: translate(-50%, -50%);
  background: radial-gradient(ellipse at center, rgba(2, 7, 13, 0.72) 0%, rgba(2, 7, 13, 0.44) 36%, rgba(2, 7, 13, 0.14) 62%, transparent 78%);
  filter: blur(12px);
  pointer-events: none;
}

.stage-eyebrow {
  font-family: var(--mono);
  font-size: 9.5px;
  font-weight: 600;
  letter-spacing: 0.24em;
  text-transform: uppercase;
  color: rgba(154, 219, 235, 0.68);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.stage-title {
  margin: 9px 0 0;
  font-family: var(--serif);
  font-weight: 400;
  font-style: italic;
  font-size: clamp(27px, 2.8vw, 36px);
  line-height: 1.05;
  letter-spacing: -0.015em;
  color: rgba(242, 251, 253, 0.96);
  text-shadow: 0 4px 34px rgba(0, 0, 0, 0.55), 0 0 26px rgba(103, 244, 223, 0.10);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.stage-sub {
  margin-top: 8px;
  font-family: var(--mono);
  font-size: 10px;
  letter-spacing: 0.08em;
  color: rgba(151, 183, 196, 0.72);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

/* ---------------------------------------------------------------- panels */

.panel {
  position: fixed;
  top: var(--panel-top);
  bottom: var(--panel-bottom);
  z-index: 10;
  border-radius: 24px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
}

.panel.left {
  left: 24px;
  top: 96px;
  width: var(--left-w);
}

.panel.right {
  right: 24px;
  width: var(--right-w);
}

.panel-scroll {
  flex: 1;
  overflow-y: auto;
  overflow-x: hidden;
  padding: 18px 21px 12px;
  scrollbar-width: thin;
  scrollbar-color: rgba(120, 180, 200, 0.25) transparent;
  overscroll-behavior: contain;
}

.panel-scroll::-webkit-scrollbar {
  width: 7px;
}

.panel-scroll::-webkit-scrollbar-thumb {
  background: rgba(120, 180, 200, 0.22);
  border-radius: 99px;
  border: 2px solid transparent;
  background-clip: content-box;
}

.panel-scroll::-webkit-scrollbar-track {
  background: transparent;
}

.panel-close {
  display: none;
  position: absolute;
  top: 14px;
  right: 14px;
  width: 32px;
  height: 32px;
  border-radius: 50%;
  border: 1px solid var(--line);
  background: rgba(3, 9, 16, 0.7);
  color: var(--muted);
  font-size: 18px;
  line-height: 1;
  z-index: 3;
}

.eyebrow {
  font-family: var(--mono);
  font-size: 9.5px;
  font-weight: 600;
  letter-spacing: 0.2em;
  text-transform: uppercase;
  color: rgba(140, 200, 216, 0.62);
}

.panel-title {
  margin: 8px 0 0;
  font-family: var(--serif);
  font-weight: 400;
  font-size: 25px;
  line-height: 1.08;
  letter-spacing: -0.01em;
  color: #f4fbfd;
}

.panel-copy {
  margin: 8px 0 0;
  font-size: 12px;
  line-height: 1.5;
  color: var(--muted);
}

.lede {
  margin: 11px 0 0;
  padding-left: 11px;
  border-left: 1px solid rgba(103, 244, 223, 0.28);
  font-size: 11.5px;
  line-height: 1.55;
  color: rgba(148, 179, 192, 0.9);
}

/* ---------------------------------------------------------------- fields */

.field {
  margin-top: 14px;
}

.field-label {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 10px;
  margin-bottom: 6px;
  font-family: var(--mono);
  font-size: 9.5px;
  font-weight: 600;
  letter-spacing: 0.17em;
  text-transform: uppercase;
  color: rgba(165, 200, 213, 0.84);
}

.field-hint {
  font-weight: 500;
  letter-spacing: 0.06em;
  color: var(--dim);
  text-transform: none;
  font-size: 9.5px;
}

.field-note {
  margin: 5px 0 0;
  font-size: 11px;
  line-height: 1.42;
  color: var(--dim);
}

textarea,
.select,
input[type="number"] {
  width: 100%;
  border: 1px solid var(--line);
  border-radius: 13px;
  background: var(--well);
  color: var(--ink);
  outline: none;
  transition: border-color 0.2s ease, box-shadow 0.2s ease, background 0.2s ease;
}

textarea {
  min-height: 62px;
  max-height: 150px;
  resize: vertical;
  padding: 10px 12px;
  font-size: 13px;
  line-height: 1.5;
  letter-spacing: 0.002em;
  scrollbar-width: thin;
}

textarea::placeholder {
  color: rgba(120, 146, 160, 0.65);
}

textarea:focus,
.select:focus,
input[type="number"]:focus {
  border-color: rgba(103, 244, 223, 0.55);
  box-shadow: 0 0 0 3px rgba(103, 244, 223, 0.08), 0 0 24px rgba(103, 244, 223, 0.06) inset;
  background: rgba(2, 9, 17, 0.78);
}

.select {
  appearance: none;
  -webkit-appearance: none;
  height: 40px;
  padding: 0 38px 0 13px;
  font-size: 13px;
  cursor: pointer;
  background-image:
    linear-gradient(45deg, transparent 50%, rgba(160, 205, 220, 0.8) 50%),
    linear-gradient(135deg, rgba(160, 205, 220, 0.8) 50%, transparent 50%);
  background-position:
    calc(100% - 19px) 16px,
    calc(100% - 14px) 16px;
  background-size: 5px 5px, 5px 5px;
  background-repeat: no-repeat;
  text-overflow: ellipsis;
}

.select option {
  background: #07111d;
  color: var(--ink);
}

.select:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.seed-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  gap: 8px;
}

input[type="number"] {
  height: 40px;
  padding: 0 12px;
  font-family: var(--mono);
  font-size: 13px;
  font-variant-numeric: tabular-nums;
}

input[type="number"]::-webkit-outer-spin-button,
input[type="number"]::-webkit-inner-spin-button {
  -webkit-appearance: none;
  margin: 0;
}

input[type="number"] {
  -moz-appearance: textfield;
  appearance: textfield;
}

.btn-secondary {
  height: 40px;
  padding: 0 14px;
  border-radius: 13px;
  border: 1px solid var(--line);
  background: rgba(10, 24, 40, 0.74);
  color: var(--ink);
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.03em;
  white-space: nowrap;
  transition: border-color 0.2s ease, background 0.2s ease, transform 0.15s ease, color 0.2s ease;
}

.btn-secondary:hover {
  border-color: rgba(103, 244, 223, 0.45);
  background: rgba(16, 38, 56, 0.86);
  color: #fff;
}

.btn-secondary:active {
  transform: translateY(1px);
}

.seed-links {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
  margin-top: 5px;
}

.text-btn {
  padding: 0;
  border: 0;
  background: none;
  color: rgba(132, 226, 218, 0.88);
  font-size: 11px;
  letter-spacing: 0.01em;
  text-decoration: underline;
  text-decoration-color: rgba(103, 244, 223, 0.28);
  text-underline-offset: 3px;
  transition: color 0.2s ease, text-decoration-color 0.2s ease;
}

.text-btn:hover {
  color: #fff;
  text-decoration-color: rgba(103, 244, 223, 0.8);
}

.mini-note {
  font-size: 10px;
  line-height: 1.45;
  color: var(--faint);
}

.prompt-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  margin-top: 6px;
}

.prompt-chip {
  border: 1px solid rgba(150, 222, 255, 0.10);
  background: rgba(7, 18, 31, 0.55);
  color: rgba(150, 180, 193, 0.86);
  border-radius: 999px;
  padding: 4px 9px;
  font-size: 10px;
  line-height: 1.3;
  transition: color 0.2s ease, border-color 0.2s ease, background 0.2s ease;
}

.prompt-chip:hover {
  color: var(--ink);
  border-color: rgba(103, 244, 223, 0.32);
  background: rgba(13, 31, 48, 0.8);
}

.analyze-btn {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  width: 100%;
  height: 50px;
  margin-top: 0;
  padding: 0 17px;
  border: 0;
  border-radius: 15px;
  background: linear-gradient(102deg, #72f2df 0%, #8bc7ff 34%, #9a91ff 64%, #ff9db1 100%);
  color: #041018;
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.015em;
  box-shadow:
    0 12px 34px rgba(103, 244, 223, 0.16),
    0 4px 16px rgba(147, 140, 255, 0.14),
    0 1px 0 rgba(255, 255, 255, 0.5) inset;
  overflow: hidden;
  transition: transform 0.15s ease, box-shadow 0.25s ease, filter 0.25s ease;
}

.analyze-btn::before {
  content: "";
  position: absolute;
  inset: 0;
  background: linear-gradient(110deg, transparent 20%, rgba(255, 255, 255, 0.42) 45%, transparent 70%);
  transform: translateX(-120%);
  transition: transform 0.8s var(--ease);
}

.analyze-btn:hover {
  filter: brightness(1.06) saturate(1.05);
  box-shadow:
    0 16px 44px rgba(103, 244, 223, 0.24),
    0 6px 22px rgba(147, 140, 255, 0.2),
    0 1px 0 rgba(255, 255, 255, 0.55) inset;
}

.analyze-btn:hover::before {
  transform: translateX(120%);
}

.analyze-btn:active {
  transform: translateY(1px);
}

.analyze-btn:disabled {
  cursor: wait;
  filter: saturate(0.75) brightness(0.92);
}

.analyze-sub {
  font-family: var(--mono);
  font-size: 9.5px;
  font-weight: 700;
  letter-spacing: 0.04em;
  opacity: 0.62;
  white-space: nowrap;
}

.btn-spinner {
  display: none;
  width: 17px;
  height: 17px;
  border-radius: 50%;
  border: 2px solid rgba(4, 16, 24, 0.25);
  border-top-color: #041018;
  animation: spin 0.8s linear infinite;
}

.analyze-btn.is-loading .btn-spinner {
  display: inline-block;
}

.analyze-btn.is-loading .analyze-sub {
  display: none;
}

@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}

.run-facts {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 12px;
  min-height: 0;
}

.fact-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 8px;
  border-radius: 999px;
  border: 1px solid rgba(150, 222, 255, 0.10);
  background: rgba(4, 12, 21, 0.5);
  font-family: var(--mono);
  font-size: 9.5px;
  letter-spacing: 0.02em;
  color: rgba(160, 190, 203, 0.86);
  white-space: nowrap;
}

.fact-pill strong {
  color: var(--aqua);
  font-weight: 600;
}

.fact-pill.warn {
  border-color: rgba(255, 210, 128, 0.22);
  color: var(--amber);
}

.panel-cta {
  flex: 0 0 auto;
  padding: 8px 21px 11px;
  border-top: 1px solid rgba(150, 222, 255, 0.09);
  background: linear-gradient(180deg, rgba(4, 11, 20, 0.28), rgba(3, 9, 16, 0.72));
}

.left-foot {
  display: flex;
  align-items: flex-start;
  gap: 7px;
  margin-top: 9px;
  font-size: 9.5px;
  line-height: 1.45;
  color: var(--faint);
}

.dedication {
  font-family: var(--serif);
  font-style: italic;
  font-size: 10.5px;
  letter-spacing: 0.01em;
  color: rgba(164, 205, 215, 0.76);
}

.pulse-dot {
  width: 5px;
  height: 5px;
  flex: 0 0 5px;
  margin-top: 4px;
  border-radius: 50%;
  background: var(--aqua);
  box-shadow: 0 0 10px var(--aqua);
}

/* ----------------------------------------------------------- right panel */

.right-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 14px;
}

.live-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  flex: 0 0 auto;
  margin-top: 2px;
  padding: 5px 8px;
  border-radius: 999px;
  border: 1px solid rgba(255, 143, 168, 0.24);
  background: rgba(255, 143, 168, 0.07);
  font-family: var(--mono);
  font-size: 8.5px;
  font-weight: 600;
  letter-spacing: 0.14em;
  color: rgba(255, 173, 191, 0.92);
}

.live-dot {
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: var(--rose);
  box-shadow: 0 0 9px rgba(255, 143, 168, 0.9);
  animation: livePulse 2.4s ease-in-out infinite;
}

@keyframes livePulse {
  0%, 100% { opacity: 0.45; transform: scale(0.85); }
  50% { opacity: 1; transform: scale(1.15); }
}

.block {
  margin-top: 19px;
  padding-top: 18px;
  border-top: 1px solid rgba(150, 222, 255, 0.10);
}

.block-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
}

.block-title {
  margin: 0;
  font-family: var(--serif);
  font-weight: 400;
  font-size: 20px;
  line-height: 1.15;
  letter-spacing: -0.005em;
  color: #f0f9fb;
}

.block-meta {
  font-family: var(--mono);
  font-size: 9.5px;
  letter-spacing: 0.05em;
  color: var(--dim);
  white-space: nowrap;
  text-align: right;
}

.range-row {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-top: 14px;
}

.range-label {
  font-family: var(--serif);
  font-style: italic;
  font-size: 19px;
  line-height: 1;
  color: var(--aqua);
  width: 16px;
  flex: 0 0 16px;
}

.range {
  --p: 50%;
  -webkit-appearance: none;
  appearance: none;
  width: 100%;
  height: 24px;
  margin: 0;
  background: transparent;
  cursor: pointer;
  outline: none;
}

.range::-webkit-slider-runnable-track {
  height: 4px;
  border-radius: 99px;
  background:
    linear-gradient(90deg, rgba(103, 244, 223, 0.85) 0%, rgba(147, 140, 255, 0.85) var(--p), rgba(140, 190, 210, 0.16) var(--p), rgba(140, 190, 210, 0.16) 100%);
}

.range::-moz-range-track {
  height: 4px;
  border-radius: 99px;
  background: rgba(140, 190, 210, 0.16);
}

.range::-moz-range-progress {
  height: 4px;
  border-radius: 99px;
  background: linear-gradient(90deg, rgba(103, 244, 223, 0.85), rgba(147, 140, 255, 0.85));
}

.range::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 14px;
  height: 14px;
  margin-top: -5px;
  border-radius: 50%;
  border: 1.5px solid rgba(240, 255, 255, 0.95);
  background: radial-gradient(circle at 40% 35%, #ffffff, #bff9ef 38%, #6ed9e8 72%, #7d7dff 100%);
  box-shadow: 0 0 0 4px rgba(103, 244, 223, 0.10), 0 0 16px rgba(103, 244, 223, 0.55);
}

.range::-moz-range-thumb {
  width: 13px;
  height: 13px;
  border-radius: 50%;
  border: 1.5px solid rgba(240, 255, 255, 0.95);
  background: radial-gradient(circle at 40% 35%, #ffffff, #bff9ef 38%, #6ed9e8 72%, #7d7dff 100%);
  box-shadow: 0 0 0 4px rgba(103, 244, 223, 0.10), 0 0 16px rgba(103, 244, 223, 0.55);
}

.mini-seg {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 4px;
  margin-top: 10px;
  padding: 4px;
  border: 1px solid rgba(150, 222, 255, 0.09);
  border-radius: 11px;
  background: rgba(2, 8, 15, 0.42);
}

.mini-seg button {
  border: 0;
  border-radius: 8px;
  padding: 6px 4px;
  background: transparent;
  color: var(--dim);
  font-size: 10.5px;
  letter-spacing: 0.02em;
  transition: color 0.2s ease, background 0.2s ease;
}

.mini-seg button:hover {
  color: var(--ink);
}

.mini-seg button.is-active {
  color: var(--aqua);
  background: rgba(103, 244, 223, 0.09);
  box-shadow: 0 0 0 1px rgba(103, 244, 223, 0.16) inset;
}

.betti-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
  margin-top: 14px;
}

.betti-cell {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  min-width: 0;
  padding: 10px 11px 9px;
  border-radius: 13px;
  border: 1px solid rgba(150, 222, 255, 0.09);
  background: linear-gradient(160deg, rgba(9, 24, 39, 0.62), rgba(4, 12, 21, 0.42));
}

.betti-symbol {
  font-family: var(--mono);
  font-size: 9.5px;
  font-weight: 600;
  letter-spacing: 0.04em;
  color: var(--dim);
}

.betti-num {
  margin-top: 3px;
  font-family: var(--mono);
  font-weight: 500;
  font-size: 27px;
  line-height: 1.05;
  font-variant-numeric: tabular-nums;
  color: var(--aqua);
  text-shadow: 0 0 22px rgba(103, 244, 223, 0.22);
  transition: color 0.25s ease;
}

.betti-cell:nth-child(2) .betti-num {
  color: #b8a8ff;
  text-shadow: 0 0 22px rgba(147, 140, 255, 0.25);
}

.betti-cell:nth-child(3) .betti-num {
  color: var(--amber);
  text-shadow: 0 0 22px rgba(255, 210, 128, 0.2);
}

.betti-label {
  margin-top: 2px;
  font-size: 10px;
  letter-spacing: 0.02em;
  color: var(--dim);
}

.counts-line {
  margin-top: 10px;
  font-family: var(--mono);
  font-size: 9.5px;
  letter-spacing: 0.04em;
  color: rgba(143, 172, 184, 0.78);
}

.micro-copy {
  margin: 9px 0 0;
  font-size: 10.5px;
  line-height: 1.55;
  color: rgba(112, 141, 155, 0.95);
}

.toggle-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 12px;
}

.chip-toggle {
  position: relative;
  border: 1px solid rgba(150, 222, 255, 0.10);
  border-radius: 999px;
  background: rgba(4, 12, 21, 0.44);
  color: var(--dim);
  padding: 6px 10px 6px 9px;
  font-size: 10.5px;
  letter-spacing: 0.02em;
  transition: color 0.2s ease, border-color 0.2s ease, background 0.2s ease, box-shadow 0.2s ease;
}

.chip-toggle::before {
  content: "";
  display: inline-block;
  width: 5px;
  height: 5px;
  margin-right: 6px;
  border-radius: 50%;
  background: rgba(120, 150, 165, 0.42);
  vertical-align: 1px;
  transition: background 0.2s ease, box-shadow 0.2s ease;
}

.chip-toggle:hover {
  color: var(--ink);
  border-color: rgba(150, 222, 255, 0.22);
}

.chip-toggle.is-on {
  color: var(--ink);
  border-color: rgba(103, 244, 223, 0.28);
  background: rgba(103, 244, 223, 0.075);
  box-shadow: 0 0 18px rgba(103, 244, 223, 0.05) inset;
}

.chip-toggle.is-on::before {
  background: var(--aqua);
  box-shadow: 0 0 8px rgba(103, 244, 223, 0.8);
}

/* --------------------------------------------------------- metric + chart */

.metric-tabs {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 3px;
  margin-top: 12px;
  padding: 4px;
  border: 1px solid rgba(150, 222, 255, 0.09);
  border-radius: 11px;
  background: rgba(2, 8, 15, 0.42);
}

.metric-tab {
  border: 0;
  border-radius: 8px;
  padding: 6px 2px;
  background: transparent;
  color: var(--dim);
  font-family: var(--mono);
  font-size: 8.5px;
  font-weight: 500;
  letter-spacing: 0.01em;
  white-space: nowrap;
  transition: color 0.2s ease, background 0.2s ease, opacity 0.2s ease;
}

.metric-tab:hover:not(:disabled) {
  color: var(--ink);
}

.metric-tab.is-active {
  color: var(--aqua);
  background: rgba(103, 244, 223, 0.09);
  box-shadow: 0 0 0 1px rgba(103, 244, 223, 0.15) inset;
}

.metric-tab:disabled {
  opacity: 0.28;
  cursor: not-allowed;
}

.chart-wrap {
  position: relative;
  margin-top: 12px;
  height: 122px;
  color: var(--aqua);
}

.metric-chart {
  display: block;
  width: 100%;
  height: 100%;
  overflow: visible;
}

.chart-grid line {
  stroke: rgba(150, 210, 230, 0.10);
  stroke-width: 1;
  stroke-dasharray: 2 5;
}

.chart-axis text {
  fill: rgba(128, 158, 172, 0.82);
  font-family: var(--mono);
  font-size: 8.5px;
  letter-spacing: 0.03em;
}

.chart-area {
  fill: url(#chartFill);
  opacity: 0.65;
}

.chart-line {
  fill: none;
  stroke: currentColor;
  stroke-width: 1.8;
  stroke-linecap: round;
  stroke-linejoin: round;
  filter: drop-shadow(0 0 4px rgba(103, 244, 223, 0.4));
}

.chart-dot {
  fill: #07131f;
  stroke: currentColor;
  stroke-width: 1.4;
}

.chart-dot.is-current {
  fill: currentColor;
  filter: drop-shadow(0 0 6px currentColor);
}

.chart-marker-line {
  stroke: rgba(240, 252, 255, 0.42);
  stroke-width: 1;
  stroke-dasharray: 2 4;
}

.chart-marker-dot {
  fill: #ffffff;
  filter: drop-shadow(0 0 7px currentColor);
}

.chart-empty {
  display: flex;
  align-items: center;
  justify-content: center;
  height: 100%;
  border: 1px dashed rgba(150, 222, 255, 0.12);
  border-radius: 12px;
  color: var(--dim);
  font-size: 11px;
}

.barcode-wrap {
  margin-top: 10px;
  padding: 9px 10px 8px;
  border-radius: 11px;
  border: 1px solid rgba(150, 222, 255, 0.08);
  background: rgba(2, 8, 15, 0.35);
}

.barcode-label {
  font-family: var(--mono);
  font-size: 8.5px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--dim);
}

.barcode {
  position: relative;
  height: 30px;
  margin-top: 7px;
  border-bottom: 1px solid rgba(150, 222, 255, 0.16);
}

.barcode-bar {
  position: absolute;
  height: 3px;
  min-width: 2px;
  border-radius: 2px;
  background: linear-gradient(90deg, var(--aqua), var(--iris) 60%, var(--rose));
  opacity: 0.86;
  box-shadow: 0 0 6px rgba(147, 140, 255, 0.28);
}

.readout-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 14px;
  margin-top: 10px;
}

.readout-value {
  font-family: var(--mono);
  font-weight: 500;
  font-size: 25px;
  line-height: 1;
  font-variant-numeric: tabular-nums;
  color: #f3fcfe;
}

.readout-unit {
  margin-left: 5px;
  font-family: var(--mono);
  font-size: 9.5px;
  color: var(--dim);
}

.readout-sub {
  font-family: var(--mono);
  font-size: 9px;
  line-height: 1.4;
  letter-spacing: 0.02em;
  color: var(--dim);
  text-align: right;
}

.notice {
  margin-top: 12px;
  padding: 10px 11px;
  border-radius: 11px;
  border: 1px solid rgba(255, 210, 128, 0.18);
  background: rgba(255, 210, 128, 0.04);
  font-size: 11px;
  line-height: 1.5;
  color: rgba(224, 196, 148, 0.9);
}

/* ------------------------------------------------------------- next token */

.entropy-pill {
  display: inline-flex;
  align-items: baseline;
  gap: 5px;
  padding: 4px 8px;
  border-radius: 999px;
  border: 1px solid rgba(150, 222, 255, 0.10);
  background: rgba(4, 12, 21, 0.46);
  font-family: var(--mono);
  font-size: 9px;
  color: var(--dim);
  white-space: nowrap;
}

.entropy-pill strong {
  color: var(--sky);
  font-weight: 600;
  font-size: 10px;
}

.token-bars {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin-top: 13px;
}

.token-bar-row {
  display: grid;
  grid-template-columns: 76px minmax(0, 1fr) 42px;
  align-items: center;
  gap: 9px;
}

.token-bar-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-family: var(--mono);
  font-size: 10.5px;
  color: rgba(225, 241, 246, 0.92);
}

.token-bar-track {
  position: relative;
  height: 5px;
  border-radius: 99px;
  background: rgba(130, 170, 190, 0.12);
  overflow: hidden;
}

.token-bar-fill {
  position: absolute;
  inset: 0 auto 0 0;
  width: 0;
  border-radius: 99px;
  background: linear-gradient(90deg, rgba(103, 244, 223, 0.95), rgba(94, 200, 255, 0.85) 55%, rgba(147, 140, 255, 0.9));
  box-shadow: 0 0 10px rgba(94, 200, 255, 0.35);
  transition: width 0.7s var(--ease);
}

.token-bar-pct {
  font-family: var(--mono);
  font-size: 9.5px;
  text-align: right;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}

/* --------------------------------------------------------------- research */

.lit-list {
  display: flex;
  flex-direction: column;
  gap: 11px;
  margin-top: 13px;
}

.lit-card {
  display: block;
  position: relative;
  padding: 1px 0 1px 12px;
  border-left: 1px solid rgba(150, 222, 255, 0.16);
  text-decoration: none;
  transition: border-color 0.25s ease;
}

.lit-card::before {
  content: "";
  position: absolute;
  left: -1px;
  top: 0;
  bottom: 0;
  width: 1px;
  background: linear-gradient(180deg, var(--aqua), var(--iris) 55%, transparent);
  opacity: 0;
  transition: opacity 0.25s ease;
}

.lit-card:hover {
  border-color: rgba(150, 222, 255, 0.32);
}

.lit-card:hover::before {
  opacity: 1;
}

.lit-meta {
  display: flex;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 4px 7px;
  font-family: var(--mono);
  font-size: 8.5px;
  letter-spacing: 0.04em;
  color: var(--dim);
}

.lit-tag {
  padding: 1px 5px;
  border-radius: 999px;
  border: 1px solid rgba(103, 244, 223, 0.18);
  background: rgba(103, 244, 223, 0.05);
  color: rgba(132, 228, 217, 0.86);
  font-size: 8px;
  letter-spacing: 0.05em;
}

.lit-title {
  margin-top: 4px;
  font-family: var(--serif);
  font-size: 14px;
  line-height: 1.25;
  color: rgba(238, 249, 251, 0.95);
}

.lit-finding {
  margin-top: 4px;
  font-size: 10.5px;
  line-height: 1.5;
  color: rgba(135, 165, 179, 0.95);
}

.methods {
  margin-top: 15px;
  padding-top: 12px;
  border-top: 1px dashed rgba(150, 222, 255, 0.10);
}

.methods summary {
  cursor: pointer;
  list-style: none;
  font-family: var(--mono);
  font-size: 9px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: rgba(151, 186, 200, 0.86);
  transition: color 0.2s ease;
}

.methods summary::-webkit-details-marker {
  display: none;
}

.methods summary::before {
  content: "+";
  display: inline-block;
  width: 14px;
  color: var(--aqua);
}

.methods[open] summary::before {
  content: "−";
}

.methods summary:hover {
  color: var(--ink);
}

.methods ul {
  margin: 10px 0 0;
  padding: 0 0 0 14px;
  display: flex;
  flex-direction: column;
  gap: 7px;
  font-size: 10.5px;
  line-height: 1.55;
  color: rgba(118, 146, 160, 0.96);
}

.methods li::marker {
  color: rgba(103, 244, 223, 0.5);
}

/* -------------------------------------------------------------- transport */

.transport {
  position: fixed;
  left: calc(50% - 14px);
  bottom: 22px;
  transform: translateX(-50%);
  z-index: 12;
  width: min(600px, calc(100vw - var(--left-w) - var(--right-w) - 110px));
  display: flex;
  align-items: center;
  gap: 13px;
  padding: 13px 15px 12px 14px;
  border-radius: 21px;
}

.play-btn {
  flex: 0 0 44px;
  width: 44px;
  height: 44px;
  border-radius: 50%;
  border: 1px solid rgba(103, 244, 223, 0.34);
  background:
    radial-gradient(circle at 38% 30%, rgba(103, 244, 223, 0.26), rgba(10, 29, 44, 0.65) 55%, rgba(5, 14, 24, 0.9));
  color: #effeff;
  display: grid;
  place-items: center;
  box-shadow: 0 0 24px rgba(103, 244, 223, 0.12), 0 1px 0 rgba(255, 255, 255, 0.15) inset;
  transition: transform 0.15s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}

.play-btn:hover {
  border-color: rgba(103, 244, 223, 0.65);
  box-shadow: 0 0 30px rgba(103, 244, 223, 0.22), 0 1px 0 rgba(255, 255, 255, 0.2) inset;
}

.play-btn:active {
  transform: scale(0.95);
}

.play-btn svg {
  width: 16px;
  height: 16px;
  display: block;
}

.play-btn .ico-play {
  display: none;
  margin-left: 2px;
}

.play-btn:not(.is-playing) .ico-play {
  display: block;
}

.play-btn:not(.is-playing) .ico-pause {
  display: none;
}

.transport-body {
  flex: 1;
  min-width: 0;
}

.transport-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 10px;
  margin-bottom: 3px;
}

.transport-now {
  font-size: 10px;
  letter-spacing: 0.05em;
  color: rgba(205, 232, 239, 0.94);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.transport-pct {
  font-size: 9px;
  color: var(--dim);
  white-space: nowrap;
}

.timeline {
  position: relative;
  padding-bottom: 16px;
}

.layer-range {
  display: block;
  height: 22px;
}

.layer-range::-webkit-slider-runnable-track {
  height: 3px;
}

.layer-range::-webkit-slider-thumb {
  width: 12px;
  height: 12px;
  margin-top: -4.5px;
}

.ticks {
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  height: 16px;
}

.tick {
  position: absolute;
  bottom: 0;
  transform: translateX(-50%);
  width: 14px;
  height: 16px;
  padding: 0;
  border: 0;
  background: none;
  color: rgba(122, 150, 163, 0.72);
  font-family: var(--mono);
  font-size: 8px;
  line-height: 1;
}

.tick::before {
  content: "";
  position: absolute;
  left: 50%;
  top: 0;
  width: 3px;
  height: 3px;
  margin-left: -1.5px;
  border-radius: 50%;
  background: rgba(135, 170, 185, 0.42);
  transition: background 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease;
}

.tick-label {
  position: absolute;
  left: 50%;
  top: 6px;
  transform: translateX(-50%);
  white-space: nowrap;
  opacity: 0.82;
  transition: color 0.2s ease, opacity 0.2s ease;
}

.tick:hover::before {
  background: var(--ink);
}

.tick:hover .tick-label {
  color: var(--ink);
  opacity: 1;
}

.tick.is-active::before {
  background: var(--aqua);
  box-shadow: 0 0 8px rgba(103, 244, 223, 0.9);
  transform: scale(1.4);
}

.tick.is-active .tick-label {
  color: var(--aqua);
  opacity: 1;
}

.speed-btn {
  flex: 0 0 auto;
  height: 32px;
  min-width: 42px;
  padding: 0 9px;
  border-radius: 10px;
  border: 1px solid rgba(150, 222, 255, 0.12);
  background: rgba(4, 12, 21, 0.45);
  color: var(--muted);
  font-size: 10px;
  letter-spacing: 0.02em;
  transition: color 0.2s ease, border-color 0.2s ease, background 0.2s ease;
}

.speed-btn:hover {
  color: var(--ink);
  border-color: rgba(150, 222, 255, 0.28);
  background: rgba(12, 29, 46, 0.75);
}

.export-btn {
  flex: 0 0 auto;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 32px;
  padding: 0 10px 0 8px;
  border-radius: 10px;
  border: 1px solid rgba(103, 244, 223, 0.30);
  background: linear-gradient(145deg, rgba(12, 38, 48, 0.78), rgba(14, 22, 48, 0.78));
  color: var(--aqua);
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 0.06em;
  transition: color 0.2s ease, border-color 0.2s ease, background 0.2s ease, transform 0.15s ease, box-shadow 0.2s ease;
}

.export-btn svg {
  width: 13px;
  height: 13px;
  flex: 0 0 13px;
}

.export-btn:hover {
  color: #ffffff;
  border-color: rgba(103, 244, 223, 0.6);
  background: linear-gradient(145deg, rgba(18, 58, 68, 0.9), rgba(26, 34, 74, 0.9));
  box-shadow: 0 0 22px rgba(103, 244, 223, 0.16);
}

.export-btn:active {
  transform: translateY(1px);
}

.export-btn:disabled {
  opacity: 0.55;
  cursor: wait;
}

.export-btn[aria-expanded="true"] {
  color: #ffffff;
  border-color: rgba(103, 244, 223, 0.65);
  background: linear-gradient(145deg, rgba(18, 58, 68, 0.92), rgba(26, 34, 74, 0.92));
}

.export-menu {
  position: absolute;
  right: 10px;
  bottom: calc(100% + 11px);
  z-index: 30;
  width: min(360px, calc(100vw - 36px));
  padding: 9px;
  border-radius: 18px;
  background: linear-gradient(160deg, rgba(8, 22, 36, 0.96), rgba(4, 11, 20, 0.94));
  border: 1px solid rgba(150, 222, 255, 0.18);
  -webkit-backdrop-filter: blur(22px) saturate(130%);
  backdrop-filter: blur(22px) saturate(130%);
  box-shadow: 0 22px 60px rgba(0, 0, 0, 0.55), 0 1px 0 rgba(255, 255, 255, 0.05) inset;
  display: flex;
  flex-direction: column;
  gap: 6px;
  animation: exportMenuIn 0.24s var(--ease) both;
}

.export-menu[hidden] {
  display: none;
}

@keyframes exportMenuIn {
  from { opacity: 0; transform: translateY(7px) scale(0.985); }
  to { opacity: 1; transform: translateY(0) scale(1); }
}

.export-option {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 3px;
  width: 100%;
  padding: 10px 11px;
  border-radius: 12px;
  border: 1px solid transparent;
  background: rgba(8, 20, 33, 0.55);
  text-align: left;
  transition: background 0.2s ease, border-color 0.2s ease, transform 0.15s ease;
}

.export-option:hover {
  background: rgba(16, 42, 58, 0.86);
  border-color: rgba(103, 244, 223, 0.34);
}

.export-option:active {
  transform: translateY(1px);
}

.export-opt-title {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 12.5px;
  font-weight: 650;
  letter-spacing: 0.01em;
  color: #f2fbfd;
}

.export-opt-sub {
  font-family: var(--mono);
  font-size: 9.5px;
  line-height: 1.4;
  color: var(--muted);
}

.export-badge {
  display: inline-block;
  padding: 2px 6px;
  border-radius: 999px;
  border: 1px solid rgba(103, 244, 223, 0.34);
  background: rgba(103, 244, 223, 0.10);
  color: var(--aqua);
  font-family: var(--mono);
  font-size: 7.5px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

.export-badge.alt {
  border-color: rgba(255, 210, 128, 0.3);
  background: rgba(255, 210, 128, 0.07);
  color: var(--amber);
}

.export-menu-note {
  padding: 6px 6px 3px;
  font-size: 10px;
  line-height: 1.5;
  color: var(--faint);
}

.canvas-hint {
  position: fixed;
  left: calc(50% - 14px);
  bottom: 116px;
  transform: translateX(-50%);
  z-index: 5;
  font-family: var(--mono);
  font-size: 8.5px;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: rgba(131, 165, 180, 0.44);
  white-space: nowrap;
  pointer-events: none;
  user-select: none;
}

/* ------------------------------------------------------------ labels + UI */

.labels {
  position: fixed;
  inset: 0;
  z-index: 3;
  overflow: hidden;
  pointer-events: none;
}

.token-label {
  position: absolute;
  top: 0;
  left: 0;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  max-width: 170px;
  padding: 2px 7px 2px 6px;
  border-radius: 7px;
  border: 1px solid rgba(158, 220, 240, 0.13);
  background: rgba(3, 10, 18, 0.66);
  -webkit-backdrop-filter: blur(7px);
  backdrop-filter: blur(7px);
  color: rgba(234, 248, 251, 0.95);
  font-family: var(--mono);
  font-size: 9.5px;
  line-height: 1.35;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  box-shadow: 0 3px 14px rgba(0, 0, 0, 0.28);
  will-change: transform, opacity;
}

.token-label::before {
  content: "";
  flex: 0 0 4px;
  width: 4px;
  height: 4px;
  border-radius: 50%;
  background: var(--c, var(--aqua));
  box-shadow: 0 0 7px var(--c, var(--aqua));
}

.token-label.is-hovered {
  border-color: rgba(255, 255, 255, 0.5);
  background: rgba(8, 22, 35, 0.9);
  color: #fff;
  z-index: 2;
}

.token-label.is-hidden {
  opacity: 0;
}

/* --------------------------------------------------------------- overlays */

.loader {
  position: fixed;
  inset: 0;
  z-index: 60;
  display: grid;
  place-items: center;
  padding: 24px;
  background: radial-gradient(circle at 50% 45%, rgba(6, 22, 34, 0.56), rgba(1, 5, 10, 0.82));
  -webkit-backdrop-filter: blur(9px);
  backdrop-filter: blur(9px);
  transition: opacity 0.45s ease, visibility 0.45s ease;
}

.loader[hidden] {
  display: none;
}

.loader.is-leaving {
  opacity: 0;
  visibility: hidden;
  pointer-events: none;
}

.loader-card {
  width: min(420px, 100%);
  padding: 30px 28px 25px;
  border-radius: 24px;
  text-align: center;
  animation: cardIn 0.45s var(--ease) both;
}

@keyframes cardIn {
  from { opacity: 0; transform: translateY(12px) scale(0.985); }
  to { opacity: 1; transform: translateY(0) scale(1); }
}

.loader-manta {
  width: 76px;
  height: 76px;
  margin: 0 auto 10px;
  display: block;
  filter: drop-shadow(0 0 20px rgba(103, 244, 223, 0.26));
  animation: swim 3.2s ease-in-out infinite;
}

@keyframes swim {
  0%, 100% { transform: translateY(0) rotate(-2deg); }
  50% { transform: translateY(-8px) rotate(2deg); }
}

.loader-manta .manta-draw {
  stroke-dasharray: 220;
  stroke-dashoffset: 220;
  animation: drawManta 2.4s ease-in-out infinite;
}

.loader-manta .manta-draw.delay {
  animation-delay: 0.45s;
}

@keyframes drawManta {
  0% { stroke-dashoffset: 220; opacity: 0.4; }
  45%, 65% { stroke-dashoffset: 0; opacity: 1; }
  100% { stroke-dashoffset: -220; opacity: 0.15; }
}

.loader-eyebrow {
  font-family: var(--mono);
  font-size: 9px;
  font-weight: 600;
  letter-spacing: 0.22em;
  text-transform: uppercase;
  color: rgba(137, 208, 223, 0.72);
}

.loader-title {
  margin-top: 10px;
  font-family: var(--serif);
  font-style: italic;
  font-weight: 400;
  font-size: 29px;
  line-height: 1.1;
  color: #f5fcfd;
}

.loader-msg {
  min-height: 40px;
  margin-top: 9px;
  font-size: 12px;
  line-height: 1.55;
  color: var(--muted);
}

.loader-track {
  position: relative;
  height: 3px;
  margin-top: 15px;
  overflow: hidden;
  border-radius: 99px;
  background: rgba(130, 175, 195, 0.14);
}

.loader-track span {
  position: absolute;
  top: 0;
  bottom: 0;
  left: 0;
  width: 42%;
  border-radius: 99px;
  background: linear-gradient(90deg, transparent, var(--aqua), var(--iris), transparent);
  animation: loaderSweep 1.7s ease-in-out infinite;
}

.loader.is-determinate .loader-track span {
  left: 0;
  width: var(--loader-p, 4%);
  transform: none;
  animation: none;
  background: linear-gradient(90deg, var(--aqua), var(--sky) 36%, var(--iris) 70%, var(--rose));
  opacity: 0.95;
  transition: width 0.38s var(--ease);
}

.loader.is-determinate .loader-track::after {
  content: "";
  position: absolute;
  inset: 0;
  width: 38%;
  background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.42), transparent);
  animation: loaderSweep 1.8s ease-in-out infinite;
}

@keyframes loaderSweep {
  0% { transform: translateX(-120%); }
  100% { transform: translateX(330%); }
}

.loader-note {
  min-height: 16px;
  margin-top: 12px;
  font-size: 10px;
  line-height: 1.5;
  color: var(--faint);
}

.toast {
  position: fixed;
  top: 134px;
  left: 50%;
  z-index: 70;
  max-width: min(560px, calc(100vw - 32px));
  padding: 11px 14px 11px 13px;
  border-radius: 13px;
  border: 1px solid rgba(255, 143, 168, 0.3);
  background: rgba(24, 9, 16, 0.88);
  -webkit-backdrop-filter: blur(16px);
  backdrop-filter: blur(16px);
  box-shadow: 0 18px 50px rgba(0, 0, 0, 0.45);
  color: #ffe9ed;
  font-size: 12px;
  line-height: 1.5;
  opacity: 0;
  pointer-events: none;
  transform: translate(-50%, -8px);
  transition: opacity 0.28s ease, transform 0.28s var(--ease);
}

.toast.is-visible {
  opacity: 1;
  pointer-events: auto;
  transform: translate(-50%, 0);
  cursor: pointer;
}

.toast.is-info {
  border-color: rgba(103, 244, 223, 0.28);
  background: rgba(4, 18, 26, 0.9);
  color: #e9fbf8;
}

/* ------------------------------------------------------------- responsive */

@media (max-width: 1260px) {
  :root {
    --left-w: 314px;
    --right-w: 338px;
  }
  .panel.left,
  .panel.right {
    border-radius: 22px;
  }
}

@media (max-width: 1180px) {
  .drawer-toggles {
    display: flex;
  }
  .panel {
    top: 76px;
    bottom: 16px;
    width: min(374px, calc(100vw - 32px));
    transition: transform 0.42s var(--ease), opacity 0.3s ease;
    z-index: 30;
    opacity: 0;
    pointer-events: none;
    box-shadow: 0 30px 90px rgba(0, 0, 0, 0.65);
  }
  .panel.left {
    left: 16px;
    top: 76px;
    transform: translateX(calc(-100% - 28px));
  }
  .panel.right {
    right: 16px;
    transform: translateX(calc(100% + 28px));
  }
  .panel.is-open {
    transform: translateX(0);
    opacity: 1;
    pointer-events: auto;
  }
  .panel-close {
    display: block;
  }
  .stage-head {
    left: 50%;
    top: 24px;
    width: min(560px, calc(100vw - 300px));
  }
  .transport {
    left: 50%;
    width: min(680px, calc(100vw - 32px));
    bottom: 16px;
  }
  .canvas-hint {
    display: none;
  }
  .toast {
    top: 150px;
  }
}

@media (max-width: 860px) {
  .brand {
    top: 16px;
    left: 16px;
    gap: 9px;
  }
  .brand-mark {
    width: 34px;
    height: 34px;
    flex-basis: 34px;
  }
  .brand-text h1 {
    font-size: 14px;
    letter-spacing: 0.28em;
  }
  .brand-tagline {
    display: none;
  }
  .drawer-toggles {
    top: 14px;
    right: 12px;
  }
  .drawer-btn {
    padding: 8px 11px;
    font-size: 10px;
  }
  .stage-head {
    top: 72px;
    width: calc(100vw - 32px);
  }
  .stage-title {
    font-size: clamp(26px, 7.6vw, 36px);
  }
  .stage-sub {
    font-size: 9px;
  }
  .panel {
    top: 118px;
  }
  .toast {
    top: 150px;
    font-size: 11.5px;
  }
  .transport {
    padding: 11px 12px 10px;
    gap: 10px;
    border-radius: 18px;
  }
  .play-btn {
    flex-basis: 40px;
    width: 40px;
    height: 40px;
  }
  .speed-btn {
    height: 30px;
    min-width: 38px;
    padding: 0 7px;
  }
  .export-btn {
    height: 30px;
    padding: 0 8px 0 7px;
  }
  .export-menu {
    right: 0;
    bottom: calc(100% + 9px);
  }
  .transport-now {
    font-size: 9px;
  }
}

@media (max-width: 560px) {
  .stage-head {
    top: 66px;
  }
  .stage-eyebrow {
    font-size: 8.5px;
    letter-spacing: 0.16em;
  }
  .stage-title {
    margin-top: 6px;
  }
  .panel {
    top: 114px;
    bottom: 10px;
    left: 10px !important;
    right: 10px !important;
    width: auto;
    border-radius: 20px;
    transform: translateY(calc(100% + 24px)) !important;
  }
  .panel.is-open {
    transform: translateY(0) !important;
  }
  .panel-scroll {
    padding: 20px 17px 18px;
  }
  .panel.left {
    top: 114px;
  }
  .transport {
    left: 10px;
    right: 10px;
    bottom: 10px;
    width: auto;
    transform: none;
  }
  .toast {
    top: 142px;
  }
  .loader-card {
    padding: 25px 20px 21px;
  }
  .loader-title {
    font-size: 25px;
  }
}

@media (max-height: 760px) and (min-width: 1181px) {
  .panel.left {
    top: 94px;
    bottom: 18px;
  }
  .panel.right {
    top: 20px;
    bottom: 18px;
  }
  .brand {
    top: 18px;
  }
  .stage-head {
    top: 22px;
  }
  .transport {
    bottom: 16px;
  }
  .canvas-hint {
    bottom: 108px;
  }
}

@media (prefers-reduced-motion: reduce) {
  .live-dot,
  .loader-manta,
  .loader-track span,
  .loader-manta .manta-draw {
    animation: none !important;
  }
}

</style>
</head>
<body>
<canvas id="gl" aria-label="3D-Visualisierung des Vietoris-Rips-Komplexes"></canvas>
<div id="labels" class="labels" aria-hidden="true"></div>

<header class="brand">
  <svg class="brand-mark" viewBox="0 0 64 64" fill="none" aria-hidden="true">
    <defs>
      <linearGradient id="brandGrad" x1="6" y1="12" x2="58" y2="54" gradientUnits="userSpaceOnUse">
        <stop offset="0" stop-color="#67f4df"/>
        <stop offset="0.55" stop-color="#938cff"/>
        <stop offset="1" stop-color="#ff8fa8"/>
      </linearGradient>
      <radialGradient id="brandFill" cx="0.5" cy="0.45" r="0.55">
        <stop offset="0" stop-color="#67f4df" stop-opacity="0.2"/>
        <stop offset="1" stop-color="#938cff" stop-opacity="0.02"/>
      </radialGradient>
    </defs>
    <path d="M32 11C37 20 46 24 58 25C50 30 43 34 38 44C35 50 33 52 32 54C31 52 29 50 26 44C21 34 14 30 6 25C18 24 27 20 32 11Z" fill="url(#brandFill)" stroke="url(#brandGrad)" stroke-width="1.7" stroke-linejoin="round"/>
    <path d="M32 16L32 51M23.5 27.5C26.5 33.5 29 36 32 36C35 36 37.5 33.5 40.5 27.5" stroke="url(#brandGrad)" stroke-width="1.2" stroke-linecap="round" opacity="0.62"/>
    <circle cx="32" cy="36" r="1.7" fill="#dffdf8"/>
  </svg>
  <div class="brand-text">
    <h1>MANTA</h1>
    <p class="brand-tagline">Ein lebender Atlas der Transformergeometrie</p>
  </div>
</header>

<div class="drawer-toggles" role="group" aria-label="Panels öffnen">
  <button type="button" class="drawer-btn glass" id="toggleLeft" aria-controls="leftPanel" aria-expanded="false">Präparat</button>
  <button type="button" class="drawer-btn glass" id="toggleRight" aria-controls="rightPanel" aria-expanded="false">Notizen</button>
</div>

<div class="stage-head" id="stageHead">
  <div class="stage-eyebrow" id="stageEyebrow">MANTA · öffnet die Tiefe</div>
  <h2 class="stage-title" id="stageTitle">Ein Satz wird zur Fläche</h2>
  <div class="stage-sub" id="stageSub">Punkte · Kanten · Dreiecke · Zentrum fixiert</div>
</div>

<aside class="panel left glass" id="leftPanel" aria-label="Präparat und Steuerung">
  <button type="button" class="panel-close" data-close-panel="leftPanel" aria-label="Panel schließen">×</button>
  <div class="panel-scroll">
    <div class="panel-intro">
      <div class="eyebrow">Präparat</div>
      <h2 class="panel-title">Was soll geformt werden?</h2>
      <p class="panel-copy">Satz → Tokens → Punkte → Rips-Komplex, Schicht für Schicht.</p>
    </div>

    <div class="field">
      <label for="promptInput" class="field-label"><span>Prompt</span><span class="field-hint">6–32 Tokens · Englisch passt zu kleinen Modellen</span></label>
      <textarea id="promptInput" maxlength="600" spellcheck="false" autocomplete="off" placeholder="Schreibe einen Satz …"></textarea>
      <div class="prompt-chips" id="promptChips"></div>
    </div>

    <div class="field">
      <label for="seedInput" class="field-label"><span>Seed</span><span class="field-hint">random seed</span></label>
      <div class="seed-row">
        <input id="seedInput" type="number" min="0" max="999999" step="1" inputmode="numeric" autocomplete="off" aria-label="Random Seed">
        <button type="button" id="rollBtn" class="btn-secondary" title="Zufälligen Seed und Prompt ziehen">Würfeln</button>
      </div>
      <div class="seed-links">
        <button type="button" id="promptFromSeed" class="text-btn">↳ Prompt aus Seed ziehen</button>
        <span class="mini-note">Seed → Prompt, MDS, Random.</span>
      </div>
    </div>

    <div class="field">
      <label for="modelSelect" class="field-label"><span>Modell</span><span class="field-hint">lokal · CPU</span></label>
      <select id="modelSelect" class="select"></select>
      <p class="field-note" id="modelNote"></p>
    </div>

    <div class="field">
      <label for="reductionSelect" class="field-label"><span>Projektion in 3D</span><span class="field-hint">Alignment</span></label>
      <select id="reductionSelect" class="select"></select>
      <p class="field-note" id="reductionNote"></p>
    </div>

    <div class="run-facts" id="runFacts"></div>
  </div>
  <div class="panel-cta">
    <button type="button" id="analyzeBtn" class="analyze-btn" aria-keyshortcuts="Control+Enter Meta+Enter">
      <span class="analyze-label">Geometrie analysieren</span>
      <span class="analyze-sub">Strg/⌘ ↵</span>
      <span class="btn-spinner" aria-hidden="true"></span>
    </button>
    <div class="left-foot">
      <span class="pulse-dot" aria-hidden="true"></span>
      <span>Alles lokal · erster Lauf lädt Gewichte.<br><em class="dedication">Den Mantarochen gewidmet – aus Liebe und Respekt.</em></span>
    </div>
  </div>
</aside>

<aside class="panel right glass" id="rightPanel" aria-label="Feldnotizen und Forschung">
  <button type="button" class="panel-close" data-close-panel="rightPanel" aria-label="Panel schließen">×</button>
  <div class="panel-scroll">
    <div class="right-head">
      <div>
        <div class="eyebrow">Feldnotizen</div>
        <h2 class="panel-title">Geometrie, live gelesen</h2>
      </div>
      <span class="live-badge"><span class="live-dot" aria-hidden="true"></span>LIVE</span>
    </div>
    <p class="panel-copy" id="sourceLine">Vorschau · synthetischer Kontrollfall</p>
    <p class="lede">Jede Zahl entsteht aus diesem Prompt und diesem Lauf – keine Deko-Daten. Die Literaturkarten unten sind publizierte Befunde, keine Sollwerte für dieses Modell.</p>

    <section class="block" aria-labelledby="ripsTitle">
      <div class="block-head">
        <h3 class="block-title" id="ripsTitle">Vietoris–Rips-Komplex</h3>
        <span class="block-meta" id="epsReadout">ε 0.000</span>
      </div>
      <div class="range-row">
        <label for="epsSlider" class="range-label">ε</label>
        <input type="range" id="epsSlider" class="range" min="0" max="1" step="0.002" value="0.5" aria-label="Rips-Schwelle epsilon">
      </div>
      <div class="mini-seg" id="epsPresets" role="group" aria-label="Dichte des Komplexes">
        <button type="button" data-eps="sparse">locker</button>
        <button type="button" data-eps="balanced" class="is-active">ausgewogen</button>
        <button type="button" data-eps="dense">dicht</button>
      </div>
      <div class="betti-grid" aria-live="polite">
        <div class="betti-cell">
          <span class="betti-symbol">β₀</span>
          <strong class="betti-num" id="beta0">–</strong>
          <span class="betti-label">Inseln</span>
        </div>
        <div class="betti-cell">
          <span class="betti-symbol">β₁</span>
          <strong class="betti-num" id="beta1">–</strong>
          <span class="betti-label">Schleifen</span>
        </div>
        <div class="betti-cell">
          <span class="betti-symbol">F</span>
          <strong class="betti-num" id="triCount">–</strong>
          <span class="betti-label">Flächen</span>
        </div>
      </div>
      <div class="counts-line" id="complexCounts">V – · E – · F –</div>
      <p class="micro-copy">Kante bei d ≤ ε, Dreieck sobald alle drei Kanten ≤ ε. β₀ zählt verbundene Inseln, β₁ unabhängige Schleifen im 1-Skelett.</p>
      <div class="toggle-row" id="toggleRow" role="group" aria-label="Darstellung">
        <button type="button" class="chip-toggle is-on" data-toggle="surface" aria-pressed="true" title="Dreiecksflächen des Rips-Komplexes">Flügel</button>
        <button type="button" class="chip-toggle is-on" data-toggle="edges" aria-pressed="true" title="Kanten der 1-Skelette">Kanten</button>
        <button type="button" class="chip-toggle is-on" data-toggle="labels" aria-pressed="true" title="Token-Labels ein- und ausblenden">Labels</button>
        <button type="button" class="chip-toggle is-on" data-toggle="tide" aria-pressed="true" title="Sanfte Gezeiten-Welle in der Fläche">Gezeiten</button>
        <button type="button" class="chip-toggle is-on" data-toggle="breath" aria-pressed="true" title="ε atmet langsam um ±5,5 %">Atmen</button>
      </div>
    </section>

    <section class="block" aria-labelledby="geoTitle">
      <div class="block-head">
        <h3 class="block-title" id="geoTitle">Schichtgeometrie</h3>
        <span class="block-meta">live berechnet</span>
      </div>
      <div class="metric-tabs" id="metricTabs" role="tablist" aria-label="Forschungsmetrik"></div>
      <div class="chart-wrap" id="chartWrap">
        <svg id="metricChart" class="metric-chart" role="img" aria-label="Metrik über die Schichten"></svg>
      </div>
      <div class="barcode-wrap" id="barcodeWrap" hidden>
        <div class="barcode-label">H₁-Barcode · aktuelle Schicht · volle Filtration</div>
        <div class="barcode" id="barcode"></div>
      </div>
      <div class="readout-row">
        <div><span class="readout-value" id="metricValue">–</span><span class="readout-unit" id="metricUnit"></span></div>
        <div class="readout-sub" id="metricSub"></div>
      </div>
      <p class="micro-copy" id="metricNote"></p>
    </section>

    <section class="block" id="nextTokenBlock" aria-labelledby="nextTitle">
      <div class="block-head">
        <h3 class="block-title" id="nextTitle">Nächstes Token</h3>
        <span class="block-meta" id="nextMeta">Logits · letzte Schicht</span>
      </div>
      <div id="nextTokenBody"></div>
    </section>

    <section class="block" aria-labelledby="litTitle">
      <div class="block-head">
        <h3 class="block-title" id="litTitle">Forschungskontext</h3>
        <span class="block-meta">publiziert</span>
      </div>
      <p class="micro-copy">Sechs Befunde, die den Hintergrund für die live berechneten Kurven oben bilden. Klick öffnet die Quelle.</p>
      <div class="lit-list" id="litList"></div>
      <details class="methods">
        <summary>Methoden &amp; Caveats</summary>
        <ul>
          <li><strong>Punkte.</strong> Hidden States aller Token-Positionen (Embedding-Snapshot plus jede Schicht). Für die 3D-Geometrie werden Token-Vektoren L2-normalisiert, zentriert und pro Schicht auf RMS 1 skaliert; der Schwerpunkt jeder Schicht liegt bei (0, 0, 0) – das virtuelle Zentrum bleibt fixiert.</li>
          <li><strong>Projektion.</strong> Shared PCA nutzt eine gemeinsame 3D-Basis über alle Schichten. PCA pro Schicht, Kernel-PCA, Isomap, MDS und Laplacian (Spectral Embedding) werden pro Schicht gefittet und per orthogonalem Procrustes an die Vorschicht ausgerichtet. Entartet ein Graph, fällt die Schicht auf PCA zurück.</li>
          <li><strong>Topologie.</strong> Rips-Komplex mit Kante bei d ≤ ε und Dreieck, sobald alle drei Kanten ≤ ε. β₀ kommt aus Union-Find, β₁ = E − V + β₀ − rank<sub>GF(2)</sub>(∂₂). H₁-Bars entstehen aus der vollen Filtration bis zur 2-Skeleton; Tetraeder würden H₁ nicht verändern. „Atmen“ moduliert ε visuell um ±5,5 %.</li>
          <li><strong>Forschungsmetriken.</strong> TwoNN-Intrinsic-Dimensionality (kleine N ≤ 32 → Schätzer noisy, relative Trends lesen), effektiver Rang = exp(Entropie der normierten Kovarianz-Eigenwerte), Anisotropie = mittlere paarweise Kosinusähnlichkeit der rohen Hidden States. Logit-Lens = finale Norm + Unembedding auf Zwischenschichten (nostalgebraist 2020).</li>
          <li><strong>Grenzen.</strong> Jede 3D-Projektion verzerrt; hohe ε kollabieren den Rips-Komplex zu einem Simplex; ein Satz ist keine Population. Die Literaturwerte sind publizierte Befunde, keine auf dieses Modell kalibrierten Benchmarks.</li>
        </ul>
      </details>
    </section>
  </div>
</aside>

<div class="transport glass" id="transport" role="group" aria-label="Schicht-Morph">
  <button type="button" id="playBtn" class="play-btn is-playing" aria-label="Play/Pause" title="Play/Pause (Leertaste)">
    <svg class="ico ico-pause" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><rect x="3" y="2.5" width="3.3" height="11" rx="1"/><rect x="9.7" y="2.5" width="3.3" height="11" rx="1"/></svg>
    <svg class="ico ico-play" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M4.2 2.2 13 8 4.2 13.8Z"/></svg>
  </button>
  <div class="transport-body">
    <div class="transport-head">
      <span class="mono transport-now" id="layerReadout">–</span>
      <span class="mono transport-pct" id="morphPct">0 %</span>
    </div>
    <div class="timeline">
      <input type="range" id="layerSlider" class="range layer-range" min="0" max="1" step="0.001" value="0" aria-label="Schicht-Morph">
      <div class="ticks" id="layerTicks"></div>
    </div>
  </div>
  <button type="button" id="speedBtn" class="speed-btn" title="Geschwindigkeit wechseln">1×</button>
  <button type="button" id="exportBtn" class="export-btn" title="View exportieren – Video oder GIF (G)" aria-label="View exportieren" aria-haspopup="menu" aria-expanded="false">
    <svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M8 2.2v7.1M5.2 6.8 8 9.6l2.8-2.8M3 11.4v1.4c0 .7.6 1.2 1.2 1.2h7.6c.7 0 1.2-.6 1.2-1.2v-1.4" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"/></svg>
    <span>Export</span>
  </button>
  <div class="export-menu" id="exportMenu" role="menu" hidden>
    <button type="button" id="exportVideoBtn" class="export-option" role="menuitem">
      <span class="export-opt-title"><span class="export-badge">Smooth</span> Video · WebM/MP4</span>
      <span class="export-opt-sub">1280 px · 30 fps · Truecolor · sanfte Kamera</span>
    </button>
    <button type="button" id="exportGifBtn" class="export-option" role="menuitem">
      <span class="export-opt-title"><span class="export-badge alt">Kompatibel</span> GIF · 256 Farben</span>
      <span class="export-opt-sub">960 px · 20 fps · bis 132 Frames · 256 Farben · ohne Dithering</span>
    </button>
    <div class="export-menu-note">Beide Exporte übernehmen Labels, Flügel, Kanten und Gezeiten aus dem aktuellen View. Der Flug geht vom Embedding bis zur letzten Schicht.</div>
  </div>
</div>
<div class="canvas-hint" id="canvasHint">ziehen: rotieren · rad: zoomen · doppelklick: zentrum</div>

<div class="loader" id="loader" hidden>
  <div class="loader-card glass" role="status" aria-live="polite">
    <svg class="loader-manta" viewBox="0 0 64 64" fill="none" aria-hidden="true">
      <defs>
        <linearGradient id="loadGrad" x1="6" y1="12" x2="58" y2="54" gradientUnits="userSpaceOnUse">
          <stop offset="0" stop-color="#67f4df"/>
          <stop offset="0.55" stop-color="#938cff"/>
          <stop offset="1" stop-color="#ff8fa8"/>
        </linearGradient>
      </defs>
      <path class="manta-draw" d="M32 11C37 20 46 24 58 25C50 30 43 34 38 44C35 50 33 52 32 54C31 52 29 50 26 44C21 34 14 30 6 25C18 24 27 20 32 11Z" stroke="url(#loadGrad)" stroke-width="1.8" stroke-linejoin="round"/>
      <path class="manta-draw delay" d="M32 16L32 51M23.5 27.5C26.5 33.5 29 36 32 36C35 36 37.5 33.5 40.5 27.5" stroke="url(#loadGrad)" stroke-width="1.2" stroke-linecap="round"/>
      <circle cx="32" cy="36" r="1.8" fill="#dffdf8"/>
    </svg>
    <div class="loader-eyebrow" id="loaderEyebrow">MANTA · webt</div>
    <div class="loader-title" id="loaderTitle">Geometrie wird gewoben</div>
    <div class="loader-msg" id="loaderMsg">Die Tiefe öffnet sich …</div>
    <div class="loader-track"><span></span></div>
    <div class="loader-note" id="loaderNote"></div>
  </div>
</div>

<div class="toast" id="toast" role="alert"></div>

<script>
const BOOT = __BOOT_JSON__;
/*! gifenc v1.0.3 — MIT License — https://github.com/mattdesl/gifenc */
const GIFLib = (() => {
var X={signature:"GIF",version:"89a",trailer:59,extensionIntroducer:33,applicationExtensionLabel:255,graphicControlExtensionLabel:249,imageSeparator:44,signatureSize:3,versionSize:3,globalColorTableFlagMask:128,colorResolutionMask:112,sortFlagMask:8,globalColorTableSizeMask:7,applicationIdentifierSize:8,applicationAuthCodeSize:3,disposalMethodMask:28,userInputFlagMask:2,transparentColorFlagMask:1,localColorTableFlagMask:128,interlaceFlagMask:64,idSortFlagMask:32,localColorTableSizeMask:7};function F(t=256){let e=0,s=new Uint8Array(t);return{get buffer(){return s.buffer},reset(){e=0},bytesView(){return s.subarray(0,e)},bytes(){return s.slice(0,e)},writeByte(r){n(e+1),s[e]=r,e++},writeBytes(r,o=0,i=r.length){n(e+i);for(let c=0;c<i;c++)s[e++]=r[c+o]},writeBytesView(r,o=0,i=r.byteLength){n(e+i),s.set(r.subarray(o,o+i),e),e+=i}};function n(r){var o=s.length;if(o>=r)return;var i=1024*1024;r=Math.max(r,o*(o<i?2:1.125)>>>0),o!=0&&(r=Math.max(r,256));let c=s;s=new Uint8Array(r),e>0&&s.set(c.subarray(0,e),0)}}var O=12,J=5003,lt=[0,1,3,7,15,31,63,127,255,511,1023,2047,4095,8191,16383,32767,65535];function at(t,e,s,n,r=F(512),o=new Uint8Array(256),i=new Int32Array(J),c=new Int32Array(J)){let x=i.length,a=Math.max(2,n);o.fill(0),c.fill(0),i.fill(-1);let l=0,f=0,g=a+1,h=g,b=!1,w=h,_=(1<<w)-1,u=1<<g-1,k=u+1,B=u+2,p=0,A=s[0],z=0;for(let y=x;y<65536;y*=2)++z;z=8-z,r.writeByte(a),I(u);let d=s.length;for(let y=1;y<d;y++){t:{let m=s[y],v=(m<<O)+A,M=m<<z^A;if(i[M]===v){A=c[M];break t}let V=M===0?1:x-M;for(;i[M]>=0;)if(M-=V,M<0&&(M+=x),i[M]===v){A=c[M];break t}I(A),A=m,B<1<<O?(c[M]=B++,i[M]=v):(i.fill(-1),B=u+2,b=!0,I(u))}}return I(A),I(k),r.writeByte(0),r.bytesView();function I(y){for(l&=lt[f],f>0?l|=y<<f:l=y,f+=w;f>=8;)o[p++]=l&255,p>=254&&(r.writeByte(p),r.writeBytesView(o,0,p),p=0),l>>=8,f-=8;if((B>_||b)&&(b?(w=h,_=(1<<w)-1,b=!1):(++w,_=w===O?1<<w:(1<<w)-1)),y==k){for(;f>0;)o[p++]=l&255,p>=254&&(r.writeByte(p),r.writeBytesView(o,0,p),p=0),l>>=8,f-=8;p>0&&(r.writeByte(p),r.writeBytesView(o,0,p),p=0)}}}var $=at;function D(t,e,s){return t<<8&63488|e<<2&992|s>>3}function G(t,e,s,n){return t>>4|e&240|(s&240)<<4|(n&240)<<8}function j(t,e,s){return t>>4<<8|e&240|s>>4}function R(t,e,s){return t<e?e:t>s?s:t}function T(t){return t*t}function tt(t,e,s){var n=0,r=1e100;let o=t[e],i=o.cnt,c=o.ac,x=o.rc,a=o.gc,l=o.bc;for(var f=o.fw;f!=0;f=t[f].fw){let h=t[f],b=h.cnt,w=i*b/(i+b);if(!(w>=r)){var g=0;s&&(g+=w*T(h.ac-c),g>=r)||(g+=w*T(h.rc-x),!(g>=r)&&(g+=w*T(h.gc-a),!(g>=r)&&(g+=w*T(h.bc-l),!(g>=r)&&(r=g,n=f))))}}o.err=r,o.nn=n}function Q(){return{ac:0,rc:0,gc:0,bc:0,cnt:0,nn:0,fw:0,bk:0,tm:0,mtm:0,err:0}}function ut(t,e){let s=e==="rgb444"?4096:65536,n=new Array(s),r=t.length;if(e==="rgba4444")for(let o=0;o<r;++o){let i=t[o],c=i>>24&255,x=i>>16&255,a=i>>8&255,l=i&255,f=G(l,a,x,c),g=f in n?n[f]:n[f]=Q();g.rc+=l,g.gc+=a,g.bc+=x,g.ac+=c,g.cnt++}else if(e==="rgb444")for(let o=0;o<r;++o){let i=t[o],c=i>>16&255,x=i>>8&255,a=i&255,l=j(a,x,c),f=l in n?n[l]:n[l]=Q();f.rc+=a,f.gc+=x,f.bc+=c,f.cnt++}else for(let o=0;o<r;++o){let i=t[o],c=i>>16&255,x=i>>8&255,a=i&255,l=D(a,x,c),f=l in n?n[l]:n[l]=Q();f.rc+=a,f.gc+=x,f.bc+=c,f.cnt++}return n}function H(t,e,s={}){let{format:n="rgb565",clearAlpha:r=!0,clearAlphaColor:o=0,clearAlphaThreshold:i=0,oneBitAlpha:c=!1}=s;if(!t||!t.buffer)throw new Error("quantize() expected RGBA Uint8Array data");if(!(t instanceof Uint8Array)&&!(t instanceof Uint8ClampedArray))throw new Error("quantize() expected RGBA Uint8Array data");let x=new Uint32Array(t.buffer),a=s.useSqrt!==!1,l=n==="rgba4444",f=ut(x,n),g=f.length,h=g-1,b=new Uint32Array(g+1);for(var w=0,u=0;u<g;++u){let C=f[u];if(C!=null){var _=1/C.cnt;l&&(C.ac*=_),C.rc*=_,C.gc*=_,C.bc*=_,f[w++]=C}}T(e)/w<.022&&(a=!1);for(var u=0;u<w-1;++u)f[u].fw=u+1,f[u+1].bk=u,a&&(f[u].cnt=Math.sqrt(f[u].cnt));a&&(f[u].cnt=Math.sqrt(f[u].cnt));var k,B,p;for(u=0;u<w;++u){tt(f,u,!1);var A=f[u].err;for(B=++b[0];B>1&&(p=B>>1,!(f[k=b[p]].err<=A));B=p)b[B]=k;b[B]=u}var z=w-e;for(u=0;u<z;){for(var d;;){var I=b[1];if(d=f[I],d.tm>=d.mtm&&f[d.nn].mtm<=d.tm)break;d.mtm==h?I=b[1]=b[b[0]--]:(tt(f,I,!1),d.tm=u);var A=f[I].err;for(B=1;(p=B+B)<=b[0]&&(p<b[0]&&f[b[p]].err>f[b[p+1]].err&&p++,!(A<=f[k=b[p]].err));B=p)b[B]=k;b[B]=I}var y=f[d.nn],m=d.cnt,v=y.cnt,_=1/(m+v);l&&(d.ac=_*(m*d.ac+v*y.ac)),d.rc=_*(m*d.rc+v*y.rc),d.gc=_*(m*d.gc+v*y.gc),d.bc=_*(m*d.bc+v*y.bc),d.cnt+=y.cnt,d.mtm=++u,f[y.bk].fw=y.fw,f[y.fw].bk=y.bk,y.mtm=h}let M=[];var V=0;for(u=0;;++V){let L=R(Math.round(f[u].rc),0,255),C=R(Math.round(f[u].gc),0,255),Y=R(Math.round(f[u].bc),0,255),E=255;if(l){if(E=R(Math.round(f[u].ac),0,255),c){let st=typeof c=="number"?c:127;E=E<=st?0:255}r&&E<=i&&(L=C=Y=o,E=0)}let K=l?[L,C,Y,E]:[L,C,Y];if(xt(M,K)||M.push(K),(u=f[u].fw)==0)break}return M}function xt(t,e){for(let s=0;s<t.length;s++){let n=t[s],r=n[0]===e[0]&&n[1]===e[1]&&n[2]===e[2],o=n.length>=4&&e.length>=4?n[3]===e[3]:!0;if(r&&o)return!0}return!1}function U(t,e){var s=0,n;for(n=0;n<t.length;n++){let r=t[n]-e[n];s+=r*r}return s}function P(t,e){return e>1?Math.round(t/e)*e:t}function et(t,{roundRGB:e=5,roundAlpha:s=10,oneBitAlpha:n=null}={}){let r=new Uint32Array(t.buffer);for(let o=0;o<r.length;o++){let i=r[o],c=i>>24&255,x=i>>16&255,a=i>>8&255,l=i&255;if(c=P(c,s),n){let f=typeof n=="number"?n:127;c=c<=f?0:255}l=P(l,e),a=P(a,e),x=P(x,e),r[o]=c<<24|x<<16|a<<8|l<<0}}function nt(t,e,s="rgb565"){if(!t||!t.buffer)throw new Error("quantize() expected RGBA Uint8Array data");if(!(t instanceof Uint8Array)&&!(t instanceof Uint8ClampedArray))throw new Error("quantize() expected RGBA Uint8Array data");if(e.length>256)throw new Error("applyPalette() only works with 256 colors or less");let n=new Uint32Array(t.buffer),r=n.length,o=s==="rgb444"?4096:65536,i=new Uint8Array(r),c=new Array(o),x=s==="rgba4444";if(s==="rgba4444")for(let a=0;a<r;a++){let l=n[a],f=l>>24&255,g=l>>16&255,h=l>>8&255,b=l&255,w=G(b,h,g,f),_=w in c?c[w]:c[w]=gt(b,h,g,f,e);i[a]=_}else{let a=s==="rgb444"?j:D;for(let l=0;l<r;l++){let f=n[l],g=f>>16&255,h=f>>8&255,b=f&255,w=a(b,h,g),_=w in c?c[w]:c[w]=bt(b,h,g,e);i[l]=_}}return i}function gt(t,e,s,n,r){let o=0,i=1e100;for(let c=0;c<r.length;c++){let x=r[c],a=x[3],l=q(a-n);if(l>i)continue;let f=x[0];if(l+=q(f-t),l>i)continue;let g=x[1];if(l+=q(g-e),l>i)continue;let h=x[2];l+=q(h-s),!(l>i)&&(i=l,o=c)}return o}function bt(t,e,s,n){let r=0,o=1e100;for(let i=0;i<n.length;i++){let c=n[i],x=c[0],a=q(x-t);if(a>o)continue;let l=c[1];if(a+=q(l-e),a>o)continue;let f=c[2];a+=q(f-s),!(a>o)&&(o=a,r=i)}return r}function rt(t,e,s=5){if(!t.length||!e.length)return;let n=t.map(i=>i.slice(0,3)),r=s*s,o=t[0].length;for(let i=0;i<e.length;i++){let c=e[i];c.length<o?c=[c[0],c[1],c[2],255]:c.length>o?c=c.slice(0,3):c=c.slice();let x=N(n,c.slice(0,3),U),a=x[0],l=x[1];l>0&&l<=r&&(t[a]=c)}}function q(t){return t*t}function W(t,e,s=U){let n=Infinity,r=-1;for(let o=0;o<t.length;o++){let i=t[o],c=s(e,i);c<n&&(n=c,r=o)}return r}function N(t,e,s=U){let n=Infinity,r=-1;for(let o=0;o<t.length;o++){let i=t[o],c=s(e,i);c<n&&(n=c,r=o)}return[r,n]}function ot(t,e,s=U){return t[W(t,e,s)]}function ct(t={}){let{initialCapacity:e=4096,auto:s=!0}=t,n=F(e),r=5003,o=new Uint8Array(256),i=new Int32Array(r),c=new Int32Array(r),x=!1;return{reset(){n.reset(),x=!1},finish(){n.writeByte(X.trailer)},bytes(){return n.bytes()},bytesView(){return n.bytesView()},get buffer(){return n.buffer},get stream(){return n},writeHeader:a,writeFrame(l,f,g,h={}){let{transparent:b=!1,transparentIndex:w=0,delay:_=0,palette:u=null,repeat:k=0,colorDepth:B=8,dispose:p=-1}=h,A=!1;if(s?x||(A=!0,a(),x=!0):A=Boolean(h.first),f=Math.max(0,Math.floor(f)),g=Math.max(0,Math.floor(g)),A){if(!u)throw new Error("First frame must include a { palette } option");pt(n,f,g,u,B),it(n,u),k>=0&&dt(n,k)}let z=Math.round(_/10);wt(n,p,z,b,w);let d=Boolean(u)&&!A;ht(n,f,g,d?u:null),d&&it(n,u),yt(n,l,f,g,B,o,i,c)}};function a(){ft(n,"GIF89a")}}function wt(t,e,s,n,r){t.writeByte(33),t.writeByte(249),t.writeByte(4),r<0&&(r=0,n=!1);var o,i;n?(o=1,i=2):(o=0,i=0),e>=0&&(i=e&7),i<<=2;let c=0;t.writeByte(0|i|c|o),S(t,s),t.writeByte(r||0),t.writeByte(0)}function pt(t,e,s,n,r=8){let o=1,i=0,c=Z(n.length)-1,x=o<<7|r-1<<4|i<<3|c,a=0,l=0;S(t,e),S(t,s),t.writeBytes([x,a,l])}function dt(t,e){t.writeByte(33),t.writeByte(255),t.writeByte(11),ft(t,"NETSCAPE2.0"),t.writeByte(3),t.writeByte(1),S(t,e),t.writeByte(0)}function it(t,e){let s=1<<Z(e.length);for(let n=0;n<s;n++){let r=[0,0,0];n<e.length&&(r=e[n]),t.writeByte(r[0]),t.writeByte(r[1]),t.writeByte(r[2])}}function ht(t,e,s,n){if(t.writeByte(44),S(t,0),S(t,0),S(t,e),S(t,s),n){let r=0,o=0,i=Z(n.length)-1;t.writeByte(128|r|o|0|i)}else t.writeByte(0)}function yt(t,e,s,n,r=8,o,i,c){$(s,n,e,r,t,o,i,c)}function S(t,e){t.writeByte(e&255),t.writeByte(e>>8&255)}function ft(t,e){for(var s=0;s<e.length;s++)t.writeByte(e.charCodeAt(s))}function Z(t){return Math.max(Math.ceil(Math.log2(t)),1)}var Bt=ct
  return { GIFEncoder: ct, applyPalette: nt, quantize: H };
})();

(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const sstep = (a, b, x) => {
    const t = clamp((x - a) / (b - a), 0, 1);
    return t * t * (3 - 2 * t);
  };
  const esc = (s) =>
    String(s)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  const fmt = (v, d = 2) => {
    if (v == null || !Number.isFinite(Number(v))) return "–";
    return Number(v).toFixed(d).replace(".", ",");
  };
  const normalizePrompt = (s) => (s || "").trim().replace(/\s+/g, " ");

  const reduceMotion = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const FOV = (38 * Math.PI) / 180;
  const TAN_HALF_FOV = Math.tan(FOV / 2);

  const TOKEN_STOPS = [
    [0.0, [0.39, 0.96, 0.88]],
    [0.28, [0.35, 0.79, 1.0]],
    [0.55, [0.61, 0.56, 1.0]],
    [0.8, [0.82, 0.55, 1.0]],
    [1.0, [1.0, 0.56, 0.66]],
  ];
  const LAYER_STOPS = [
    [0.0, [0.35, 0.92, 0.85]],
    [0.35, [0.38, 0.68, 1.0]],
    [0.68, [0.63, 0.56, 1.0]],
    [1.0, [1.0, 0.6, 0.7]],
  ];

  function sampleStops(stops, u) {
    const t = clamp(u, 0, 1);
    for (let i = 0; i < stops.length - 1; i++) {
      const [a, ca] = stops[i];
      const [b, cb] = stops[i + 1];
      if (t <= b) {
        const k = (t - a) / Math.max(b - a, 1e-9);
        return [lerp(ca[0], cb[0], k), lerp(ca[1], cb[1], k), lerp(ca[2], cb[2], k)];
      }
    }
    return stops[stops.length - 1][1].slice();
  }
  const tokenColor = (u) => sampleStops(TOKEN_STOPS, u);
  const layerColor = (u) => sampleStops(LAYER_STOPS, u);
  const cssRgb = (c, alpha = 1) =>
    `rgba(${Math.round(c[0] * 255)}, ${Math.round(c[1] * 255)}, ${Math.round(c[2] * 255)}, ${alpha})`;

  const METRICS = [
    {
      key: "intrinsic",
      label: "Intrinsisch",
      title: "Intrinsische Dimension",
      source: "intrinsic_dim",
      unit: "TwoNN",
      decimals: 2,
      color: "#67f4df",
      sub: "TwoNN · kleine N",
      note: "TwoNN-Schätzer auf den zentrierten Hidden States. Bei höchstens 32 Tokens ist er noisy – lies relative Schicht-Trends, keine Populationswerte.",
    },
    {
      key: "erank",
      label: "eRank",
      title: "Effektiver Rang",
      source: "effective_rank",
      unit: "exp(H)",
      decimals: 2,
      color: "#5ec8ff",
      sub: "exp(H) der Eigenwerte",
      note: "exp(Entropie der normierten Kovarianz-Eigenwerte): wie viele Richtungen die Token-Wolke effektiv ausfüllt. Robuster auch bei wenigen Tokens.",
    },
    {
      key: "aniso",
      label: "Aniso",
      title: "Anisotropie",
      source: "anisotropy",
      unit: "cos",
      decimals: 3,
      color: "#c58bff",
      sub: "mittlere Kosinusähnlichkeit",
      note: "Mittlere paarweise Kosinusähnlichkeit der rohen Hidden States. Werte nahe 1 heißen: Die Wolke liegt in einem engen Kegel statt isotrop im Raum.",
    },
    {
      key: "logit",
      label: "Logit-Lens",
      title: "Logit-Lens-Entropie",
      source: "logit_lens_entropy",
      unit: "nats",
      decimals: 2,
      color: "#ffd280",
      sub: "nats · letzter Token",
      note: "Entropie der Nächste-Token-Verteilung, wenn finale Norm plus Unembedding auf jede Zwischenschicht angewendet werden (nostalgebraist 2020).",
    },
    {
      key: "h1",
      label: "H₁",
      title: "H₁-Persistenz",
      source: "h1_total_persistence",
      unit: "Σ",
      decimals: 3,
      color: "#ff8fa8",
      sub: "Σ (Tod − Geburt)",
      note: "Summe der endlichen H₁-Balkenlängen der Rips-Filtration: langlebige Schleifen über viele Distanzskalen. Größer heißt topologisch reicher.",
    },
  ];
  const METRIC_BY_KEY = Object.fromEntries(METRICS.map((m) => [m.key, m]));

  const state = {
    data: null,
    S: 0,
    T: 0,
    coords: null,
    layersCoords: [],
    tokenColors: [],
    dmax: 1,
    epsNorm: 0.5,
    epsBase: 0,
    epsEff: 0,
    layerPos: 0,
    direction: 1,
    playing: !reduceMotion,
    speed: 1,
    hold: 0,
    time: 0,
    tideMix: reduceMotion ? 0 : 1,
    phase: 0,
    toggles: {
      surface: true,
      edges: true,
      labels: true,
      tide: !reduceMotion,
      breath: !reduceMotion,
    },
    forceGeom: true,
    forceBetti: true,
    lastBetti: 0,
    beta: { b0: 0, b1: 0 },
    counts: { E: 0, F: 0, pct: 0 },
    complex: null,
    projected: [],
    hover: -1,
    mouse: { x: -1, y: -1, inside: false },
    dragging: false,
    dragMoved: 0,
    orbitPauseUntil: 0,
    camera: {
      yaw: 0.62,
      pitch: -0.12,
      dist: 6.4,
      targetYaw: 0.62,
      targetPitch: -0.12,
      targetDist: 6.4,
      baseDist: 6.4,
    },
    metric: "intrinsic",
    nearest: -1,
    chart: null,
    labels: [],
    loading: false,
    reprojecting: false,
    exporting: false,
    lastGifInfo: null,
    previewLoaded: false,
    loaderTimer: null,
    loaderHideTimer: null,
    toastTimer: null,
    gl: null,
    buffers: null,
    programs: null,
    targets: null,
    size: { w: 0, h: 0, dpr: 1 },
    lastStageKey: "",
    pointers: new Map(),
    pinchDist: 0,
    lastFrame: 0,
  };

  const canvas = $("#gl");

  /* ------------------------------------------------------------ matrices */

  const v3 = {
    sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
    cross: (a, b) => [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ],
    dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
    norm: (a) => {
      const l = Math.hypot(a[0], a[1], a[2]) || 1;
      return [a[0] / l, a[1] / l, a[2] / l];
    },
  };

  function mat4Perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2);
    const nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }

  function mat4LookAt(eye, target, up) {
    const z = v3.norm(v3.sub(eye, target));
    const x = v3.norm(v3.cross(up, z));
    const y = v3.cross(z, x);
    return new Float32Array([
      x[0], y[0], z[0], 0,
      x[1], y[1], z[1], 0,
      x[2], y[2], z[2], 0,
      -v3.dot(x, eye), -v3.dot(y, eye), -v3.dot(z, eye), 1,
    ]);
  }

  function mat4Mul(a, b) {
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col++) {
      for (let row = 0; row < 4; row++) {
        let sum = 0;
        for (let k = 0; k < 4; k++) sum += a[k * 4 + row] * b[col * 4 + k];
        out[col * 4 + row] = sum;
      }
    }
    return out;
  }

  function projectPoint(x, y, z, vp, w, h) {
    const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
    if (cw <= 1e-5) return null;
    const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
    const cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13];
    return {
      x: ((cx / cw) * 0.5 + 0.5) * w,
      y: (1 - ((cy / cw) * 0.5 + 0.5)) * h,
      w: cw,
    };
  }

  function computeBaseDist(extent, aspect) {
    const fit = Math.max(2.7, (extent / TAN_HALF_FOV) * 1.07);
    return fit * Math.max(1, 0.95 / Math.max(aspect, 0.2));
  }

  function refreshBaseDist(scaleCurrent = true) {
    const aspect = window.innerWidth / Math.max(window.innerHeight, 1);
    const extent = state.data ? state.data.geometry.extent : 2.0;
    const next = computeBaseDist(extent, aspect);
    const cam = state.camera;
    const old = cam.baseDist;
    if (Math.abs(next - old) > 1e-4) {
      cam.baseDist = next;
      if (scaleCurrent && old > 0) {
        const k = next / old;
        cam.targetDist = clamp(cam.targetDist * k, next * 0.38, next * 2.5);
        cam.dist = clamp(cam.dist * k, next * 0.38, next * 2.5);
      }
    }
  }

  const TIDE_GLSL = `
uniform float uTime;
uniform float uTide;
uniform float uPhase;
vec3 tide(vec3 p) {
  float wing = smoothstep(0.05, 1.15, abs(p.x));
  p.y += uTide * (0.026 + 0.075 * wing) * sin(p.x * 2.2 + p.z * 1.7 + uTime * 0.85 + uPhase);
  p.z += uTide * 0.035 * sin(p.x * 1.5 - uTime * 0.55 + uPhase * 0.6);
  p.x += uTide * 0.018 * cos(p.z * 2.0 + p.y * 1.3 + uTime * 0.45);
  return p;
}`;

  const VS_FULLSCREEN = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

  const VS_MESH = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in float aFade;
uniform mat4 uVP;
uniform mat4 uView;
${TIDE_GLSL}
out vec3 vColor;
out vec3 vPos;
out float vFade;
out float vDepth;
void main() {
  vec3 p = tide(aPos);
  vec4 viewPos = uView * vec4(p, 1.0);
  vDepth = -viewPos.z;
  gl_Position = uVP * vec4(p, 1.0);
  vColor = aColor;
  vPos = p;
  vFade = aFade;
}`;

  const FS_MESH = `#version 300 es
precision highp float;
in vec3 vColor;
in vec3 vPos;
in float vFade;
in float vDepth;
uniform vec3 uLayerColor;
uniform float uOpacity;
uniform float uTime;
out vec4 outColor;
void main() {
  vec3 col = mix(vColor, uLayerColor, 0.28);
  float fog = 1.0 - 0.46 * smoothstep(4.0, 11.0, vDepth);
  float near = 1.0 + 0.22 * (1.0 - smoothstep(3.2, 8.0, vDepth));
  float sheen = 0.84 + 0.16 * sin(vPos.x * 2.1 - vPos.z * 1.4 + vPos.y * 1.3 + uTime * 0.75);
  float a = vFade * uOpacity * fog * near * sheen;
  outColor = vec4(col * a, a);
}`;

  const VS_LINE = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPosA;
layout(location = 1) in vec3 aPosB;
layout(location = 2) in vec3 aColor;
layout(location = 3) in float aFade;
layout(location = 4) in float aT;
layout(location = 5) in float aSide;
layout(location = 6) in vec2 aTok;
uniform mat4 uVP;
uniform mat4 uView;
uniform vec2 uResolution;
uniform float uWidth;
uniform float uHover;
${TIDE_GLSL}
out vec3 vColor;
out float vFade;
out float vCross;
out float vDepth;
out float vHover;
void main() {
  vec3 pa = tide(aPosA);
  vec3 pb = tide(aPosB);
  vec4 ca = uVP * vec4(pa, 1.0);
  vec4 cb = uVP * vec4(pb, 1.0);
  vec2 na = ca.xy / ca.w;
  vec2 nb = cb.xy / cb.w;
  vec2 dir = (nb - na) * uResolution;
  float len = length(dir);
  dir = len > 1e-5 ? dir / len : vec2(1.0, 0.0);
  vec2 nrm = vec2(-dir.y, dir.x);
  vec4 clip = mix(ca, cb, aT);
  clip.xy += nrm * (2.0 / uResolution) * aSide * uWidth * clip.w;
  gl_Position = clip;
  vec4 vp = uView * vec4(mix(pa, pb, aT), 1.0);
  vDepth = -vp.z;
  vColor = aColor;
  vFade = aFade;
  vCross = aSide;
  vHover = (abs(aTok.x - uHover) < 0.5 || abs(aTok.y - uHover) < 0.5) ? 1.0 : 0.0;
}`;

  const FS_LINE = `#version 300 es
precision highp float;
in vec3 vColor;
in float vFade;
in float vCross;
in float vDepth;
in float vHover;
uniform float uOpacity;
uniform vec3 uLayerColor;
out vec4 outColor;
void main() {
  float c = clamp(vCross, -1.0, 1.0);
  float core = exp(-c * c * 4.2);
  float halo = exp(-c * c * 1.55) * 0.32;
  float fog = 1.0 - 0.52 * smoothstep(4.0, 11.0, vDepth);
  vec3 col = mix(vColor, uLayerColor, 0.18);
  col = mix(col, vec3(1.0, 0.97, 0.9), vHover * 0.42);
  float a = vFade * (core + halo) * (1.0 + vHover * 0.85) * uOpacity * fog;
  outColor = vec4(col * a, a);
}`;

  const VS_POINT = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in float aIndex;
uniform mat4 uVP;
uniform mat4 uView;
uniform float uProjScale;
uniform float uHover;
uniform float uDpr;
${TIDE_GLSL}
out vec3 vColor;
out float vDepth;
out float vHover;
void main() {
  vec3 p = tide(aPos);
  vec4 viewPos = uView * vec4(p, 1.0);
  float depth = max(-viewPos.z, 0.1);
  gl_Position = uVP * vec4(p, 1.0);
  float hov = abs(aIndex - uHover) < 0.5 ? 1.0 : 0.0;
  vHover = hov;
  float base = 0.054 * uProjScale / depth;
  gl_PointSize = clamp(base * (1.0 + hov * 0.42), 7.0 * uDpr, 74.0 * uDpr);
  vColor = mix(aColor, vec3(1.0, 0.97, 0.9), hov * 0.36);
  vDepth = depth;
}`;

  const FS_POINT = `#version 300 es
precision highp float;
in vec3 vColor;
in float vDepth;
in float vHover;
out vec4 outColor;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float r = length(q);
  if (r > 1.0) discard;
  float core = smoothstep(0.46, 0.12, r);
  float halo = exp(-r * r * 3.4) * 0.36;
  float ring = smoothstep(0.12, 0.0, abs(r - 0.56)) * 0.52;
  float fog = 1.0 - 0.42 * smoothstep(4.0, 11.0, vDepth);
  float a = (core * core * 1.0 + halo + (ring + core * 0.35) * vHover) * fog;
  outColor = vec4(vColor * a * 0.98, a);
}`;

  const VS_GRID = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aCoord;
uniform mat4 uVP;
uniform mat4 uView;
out vec2 vCoord;
out float vDepth;
void main() {
  vec4 vp = uView * vec4(aPos, 1.0);
  vDepth = -vp.z;
  vCoord = aCoord;
  gl_Position = uVP * vec4(aPos, 1.0);
}`;

  const FS_GRID = `#version 300 es
precision highp float;
in vec2 vCoord;
in float vDepth;
uniform vec3 uColor;
uniform float uOpacity;
uniform float uCell;
uniform float uFadeNear;
uniform float uFadeFar;
uniform float uAxisBoost;
out vec4 outColor;
float gridMask(vec2 p, float cell, float widthPx) {
  vec2 g = p / cell;
  vec2 fw = max(fwidth(g), vec2(1e-6));
  vec2 d = abs(fract(g - 0.5) - 0.5) / fw;
  float line = min(d.x, d.y);
  return 1.0 - smoothstep(0.0, widthPx, line);
}
float axisMask(vec2 p, float widthPx) {
  vec2 fw = max(fwidth(p), vec2(1e-6));
  vec2 d = abs(p) / fw;
  return 1.0 - smoothstep(0.0, widthPx, min(d.x, d.y));
}
void main() {
  float fine = gridMask(vCoord, uCell, 1.05);
  float major = gridMask(vCoord, uCell * 4.0, 1.35) * 0.52;
  float axes = axisMask(vCoord, 1.55) * uAxisBoost;
  float fade = smoothstep(uFadeFar, uFadeNear, length(vCoord));
  float depthFade = 1.0 - 0.30 * smoothstep(5.0, 12.0, vDepth);
  float line = max(fine * 0.70, max(major, axes));
  float a = line * fade * depthFade * uOpacity;
  outColor = vec4(uColor * a, a);
}`;

  const FS_BRIGHT = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTex;
uniform float uThreshold;
out vec4 outColor;
void main() {
  vec3 c = texture(uTex, vUv).rgb;
  float l = max(c.r, max(c.g, c.b));
  float k = max(l - uThreshold, 0.0) / max(l, 1e-5);
  outColor = vec4(c * k, 1.0);
}`;

  const FS_BLUR = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uDir;
out vec4 outColor;
void main() {
  vec3 c = texture(uTex, vUv).rgb * 0.227027;
  c += (texture(uTex, vUv + uDir * 1.384615).rgb + texture(uTex, vUv - uDir * 1.384615).rgb) * 0.316216;
  c += (texture(uTex, vUv + uDir * 3.230769).rgb + texture(uTex, vUv - uDir * 3.230769).rgb) * 0.070270;
  outColor = vec4(c, 1.0);
}`;

  const FS_COMPOSITE = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform vec2 uRes;
uniform float uTime;
uniform float uAspect;
uniform float uBloomStrength;
uniform float uPresence;
out vec4 outColor;
float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
void main() {
  vec2 uv = vUv;
  vec2 q = (uv - 0.5) * vec2(uAspect, 1.0);
  float r = length(q);
  vec3 bg = mix(vec3(0.0008, 0.0019, 0.0040), vec3(0.0050, 0.0165, 0.0290), smoothstep(0.92, 0.0, r));
  vec2 c = (uv - vec2(0.50, 0.54)) * vec2(uAspect, 1.0);
  bg += vec3(0.0065, 0.0205, 0.0320) * exp(-dot(c, c) * 5.2);
  bg += vec3(0.0022, 0.0060, 0.0095) * smoothstep(0.15, 0.95, uv.y);
  vec3 scene = texture(uScene, uv).rgb;
  vec3 bloom = texture(uBloom, uv).rgb;
  vec3 col = bg + scene * uPresence + bloom * uBloomStrength;
  col *= 1.0 - 0.58 * smoothstep(0.40, 1.06, r);
  float grain = (hash21(uv * uRes + uTime * 37.0) - 0.5);
  col += grain * 0.0045;
  col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
  col = clamp(col, 0.0, 1.0);
  col = pow(col, vec3(1.0 / 2.2));
  outColor = vec4(col, 1.0);
}`;

  function compileShader(gl, type, source) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, source);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error("Shader compile failed: " + log);
    }
    return sh;
  }

  function createProgram(gl, vsSource, fsSource) {
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSource);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSource);
    const program = gl.createProgram();
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(program);
      gl.deleteProgram(program);
      throw new Error("Program link failed: " + log);
    }
    const uniforms = {};
    const n = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) {
      const info = gl.getActiveUniform(program, i);
      if (!info) continue;
      const name = info.name.replace(/\[0\]$/, "");
      uniforms[name] = gl.getUniformLocation(program, name);
    }
    return { program, uniforms };
  }

  function createTarget(gl, w, h, hdr) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (hdr) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    }
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.deleteFramebuffer(fbo);
      gl.deleteTexture(tex);
      return null;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { tex, fbo, w, h };
  }

  function destroyTarget(gl, t) {
    if (!t) return;
    gl.deleteFramebuffer(t.fbo);
    gl.deleteTexture(t.tex);
  }

  function makeVAO(gl, buffer, layout) {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    const stride = layout.reduce((s, a) => s + a[1], 0);
    let offset = 0;
    for (const [loc, size] of layout) {
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride * 4, offset * 4);
      offset += size;
    }
    gl.bindVertexArray(null);
    return { vao, stride };
  }

  function buildGridMesh() {
    const floorY = -1.56;
    const wallZ = -2.62;
    const ext = 2.9;
    const wallTop = 1.72;
    const data = new Float32Array(12 * 5);
    let i = 0;
    const v = (x, y, z, u, w) => {
      data[i++] = x; data[i++] = y; data[i++] = z;
      data[i++] = u; data[i++] = w;
    };
    v(-ext, floorY, -ext, -ext, -ext);
    v(ext, floorY, -ext, ext, -ext);
    v(ext, floorY, ext, ext, ext);
    v(-ext, floorY, -ext, -ext, -ext);
    v(ext, floorY, ext, ext, ext);
    v(-ext, floorY, ext, -ext, ext);
    v(-ext, floorY, wallZ, -ext, floorY);
    v(ext, floorY, wallZ, ext, floorY);
    v(ext, wallTop, wallZ, ext, wallTop);
    v(-ext, floorY, wallZ, -ext, floorY);
    v(ext, wallTop, wallZ, ext, wallTop);
    v(-ext, wallTop, wallZ, -ext, wallTop);
    return data;
  }

  function initGL() {
    const gl = canvas.getContext("webgl2", {
      antialias: false,
      alpha: false,
      depth: false,
      stencil: false,
      premultipliedAlpha: false,
      powerPreference: "high-performance",
    });
    if (!gl) throw new Error("WebGL2 wird nicht unterstützt.");
    state.gl = gl;

    let hdr = !!gl.getExtension("EXT_color_buffer_float");
    const probe = hdr ? createTarget(gl, 4, 4, true) : null;
    if (probe) destroyTarget(gl, probe);
    else hdr = false;

    const programs = {
      mesh: createProgram(gl, VS_MESH, FS_MESH),
      line: createProgram(gl, VS_LINE, FS_LINE),
      point: createProgram(gl, VS_POINT, FS_POINT),
      grid: createProgram(gl, VS_GRID, FS_GRID),
      bright: createProgram(gl, VS_FULLSCREEN, FS_BRIGHT),
      blur: createProgram(gl, VS_FULLSCREEN, FS_BLUR),
      composite: createProgram(gl, VS_FULLSCREEN, FS_COMPOSITE),
    };
    state.programs = programs;

    const emptyVao = gl.createVertexArray();
    const buffers = {
      emptyVao,
      mesh: gl.createBuffer(),
      line: gl.createBuffer(),
      point: gl.createBuffer(),
      grid: gl.createBuffer(),
    };
    buffers.meshVao = makeVAO(gl, buffers.mesh, [[0, 3], [1, 3], [2, 1]]);
    buffers.lineVao = makeVAO(gl, buffers.line, [[0, 3], [1, 3], [2, 3], [3, 1], [4, 1], [5, 1], [6, 2]]);
    buffers.pointVao = makeVAO(gl, buffers.point, [[0, 3], [1, 3], [2, 1]]);
    buffers.gridVao = makeVAO(gl, buffers.grid, [[0, 3], [1, 2]]);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffers.grid);
    gl.bufferData(gl.ARRAY_BUFFER, buildGridMesh(), gl.STATIC_DRAW);
    state.buffers = buffers;

    state.targets = { scene: null, bloomA: null, bloomB: null, hdr, w: 0, h: 0 };
    resizeGL();

    for (const name of ["point", "mesh", "line"]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffers[name]);
      gl.bufferData(gl.ARRAY_BUFFER, 4, gl.DYNAMIC_DRAW);
    }
    return gl;
  }

  function allocateTargets(w, h) {
    const gl = state.gl;
    if (!gl) return;
    const t = state.targets;
    if (t.scene) destroyTarget(gl, t.scene);
    if (t.bloomA) destroyTarget(gl, t.bloomA);
    if (t.bloomB) destroyTarget(gl, t.bloomB);
    let scene = createTarget(gl, w, h, t.hdr);
    if (!scene && t.hdr) {
      t.hdr = false;
      scene = createTarget(gl, w, h, false);
    }
    const bw = Math.max(1, Math.ceil(w / 2));
    const bh = Math.max(1, Math.ceil(h / 2));
    t.scene = scene;
    t.bloomA = createTarget(gl, bw, bh, t.hdr);
    t.bloomB = createTarget(gl, bw, bh, t.hdr);
    t.w = w;
    t.h = h;
  }

  function resizeGL() {
    if (!state.gl) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 1.75);
    const w = Math.max(1, Math.round(window.innerWidth * dpr));
    const h = Math.max(1, Math.round(window.innerHeight * dpr));
    state.size = { w, h, dpr };
    if (canvas.width !== w || canvas.height !== h || !state.targets.scene) {
      canvas.width = w;
      canvas.height = h;
      allocateTargets(w, h);
    }
  }

  function makeUniformSetters(gl) {
    return {
      u1: (p, n, v) => { const l = p.uniforms[n]; if (l) gl.uniform1f(l, v); },
      u2: (p, n, a, b) => { const l = p.uniforms[n]; if (l) gl.uniform2f(l, a, b); },
      u3: (p, n, a, b, c) => { const l = p.uniforms[n]; if (l) gl.uniform3f(l, a, b, c); },
      um4: (p, n, m) => { const l = p.uniforms[n]; if (l) gl.uniformMatrix4fv(l, false, m); },
      utex: (p, n, unit, tex) => {
        const l = p.uniforms[n];
        if (l) {
          gl.activeTexture(gl.TEXTURE0 + unit);
          gl.bindTexture(gl.TEXTURE_2D, tex);
          gl.uniform1i(l, unit);
        }
      },
    };
  }

  function cameraMatrices() {
    const cam = state.camera;
    const aspect = state.size.w / Math.max(state.size.h, 1);
    const cp = Math.cos(cam.pitch);
    const eye = [cam.dist * cp * Math.sin(cam.yaw), cam.dist * Math.sin(cam.pitch), cam.dist * cp * Math.cos(cam.yaw)];
    const view = mat4LookAt(eye, [0, 0, 0], [0, 1, 0]);
    const proj = mat4Perspective(FOV, aspect, 0.05, 80);
    return { view, proj, vp: mat4Mul(proj, view), eye, aspect, projScale: state.size.h / (2 * TAN_HALF_FOV) };
  }

  function renderFrame(cam) {
    const gl = state.gl;
    if (!gl || !state.targets || !state.targets.scene || !state.programs || !state.buffers) return;
    const U = makeUniformSetters(gl);
    const P = state.programs;
    const t = state.targets;
    const W = state.size.w, H = state.size.h, dpr = state.size.dpr;
    const layerT = state.S > 1 ? state.layerPos / (state.S - 1) : 0;
    const lc = layerColor(layerT);
    const presence = state.data ? 1 : 0;

    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.scene.fbo);
    gl.viewport(0, 0, t.scene.w, t.scene.h);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE);

    const projScale = t.scene.h / (2 * TAN_HALF_FOV);
    const phase = state.phase;

    if (state.data) {
      gl.useProgram(P.grid.program);
      U.um4(P.grid, "uVP", cam.vp);
      U.um4(P.grid, "uView", cam.view);
      U.u3(P.grid, "uColor", 0.36, 0.72, 0.78);
      gl.bindVertexArray(state.buffers.gridVao.vao);
      U.u1(P.grid, "uCell", 0.5);
      U.u1(P.grid, "uOpacity", 0.30);
      U.u1(P.grid, "uFadeNear", 0.45);
      U.u1(P.grid, "uFadeFar", 3.05);
      U.u1(P.grid, "uAxisBoost", 0.72);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      U.u1(P.grid, "uOpacity", 0.13);
      U.u1(P.grid, "uFadeNear", 0.25);
      U.u1(P.grid, "uFadeFar", 2.85);
      U.u1(P.grid, "uAxisBoost", 0.34);
      gl.drawArrays(gl.TRIANGLES, 6, 6);

      const hover = state.hover >= 0 ? state.hover : -1;

      if (state.toggles.surface && state.meshCount > 0) {
        gl.useProgram(P.mesh.program);
        U.um4(P.mesh, "uVP", cam.vp);
        U.um4(P.mesh, "uView", cam.view);
        U.u1(P.mesh, "uTime", state.time);
        U.u1(P.mesh, "uTide", state.tideMix);
        U.u1(P.mesh, "uPhase", phase);
        U.u3(P.mesh, "uLayerColor", lc[0], lc[1], lc[2]);
        U.u1(P.mesh, "uOpacity", 0.026);
        gl.bindVertexArray(state.buffers.meshVao.vao);
        gl.drawArrays(gl.TRIANGLES, 0, state.meshCount);
      }

      if (state.toggles.edges && state.lineCount > 0) {
        gl.useProgram(P.line.program);
        U.um4(P.line, "uVP", cam.vp);
        U.um4(P.line, "uView", cam.view);
        U.u1(P.line, "uTime", state.time);
        U.u1(P.line, "uTide", state.tideMix);
        U.u1(P.line, "uPhase", phase);
        U.u2(P.line, "uResolution", t.scene.w, t.scene.h);
        U.u1(P.line, "uWidth", 1.10 * dpr);
        U.u1(P.line, "uHover", hover);
        U.u3(P.line, "uLayerColor", lc[0], lc[1], lc[2]);
        U.u1(P.line, "uOpacity", 0.46);
        gl.bindVertexArray(state.buffers.lineVao.vao);
        gl.drawArrays(gl.TRIANGLES, 0, state.lineCount);
      }

      gl.useProgram(P.point.program);
      U.um4(P.point, "uVP", cam.vp);
      U.um4(P.point, "uView", cam.view);
      U.u1(P.point, "uTime", state.time);
      U.u1(P.point, "uTide", state.tideMix);
      U.u1(P.point, "uPhase", phase);
      U.u1(P.point, "uProjScale", projScale);
      U.u1(P.point, "uHover", hover);
      U.u1(P.point, "uDpr", dpr);
      gl.bindVertexArray(state.buffers.pointVao.vao);
      gl.drawArrays(gl.POINTS, 0, state.T);
    }

    gl.disable(gl.BLEND);
    gl.bindVertexArray(state.buffers.emptyVao);

    const bw = t.bloomA.w, bh = t.bloomA.h;
    gl.useProgram(P.bright.program);
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.bloomA.fbo);
    gl.viewport(0, 0, bw, bh);
    U.utex(P.bright, "uTex", 0, t.scene.tex);
    U.u1(P.bright, "uThreshold", 0.66);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    const blurPass = (src, dst, dx, dy, radius) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
      gl.viewport(0, 0, bw, bh);
      gl.useProgram(P.blur.program);
      U.utex(P.blur, "uTex", 0, src.tex);
      U.u2(P.blur, "uDir", (dx * radius) / bw, (dy * radius) / bh);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
    blurPass(t.bloomA, t.bloomB, 1, 0, 1.0);
    blurPass(t.bloomB, t.bloomA, 0, 1, 1.0);
    blurPass(t.bloomA, t.bloomB, 1, 0, 1.8);
    blurPass(t.bloomB, t.bloomA, 0, 1, 1.8);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, W, H);
    gl.useProgram(P.composite.program);
    U.utex(P.composite, "uScene", 0, t.scene.tex);
    U.utex(P.composite, "uBloom", 1, t.bloomA.tex);
    U.u2(P.composite, "uRes", W, H);
    U.u1(P.composite, "uTime", state.time);
    U.u1(P.composite, "uAspect", W / H);
    U.u1(P.composite, "uBloomStrength", 0.46);
    U.u1(P.composite, "uPresence", presence);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
  }

  function buildComplex(X, eps, dmax) {
    const T = state.T;
    const D = state.dist || (state.dist = new Float32Array(T * T));
    D.fill(0);
    for (let i = 0; i < T; i++) {
      const xi = X[i * 3], yi = X[i * 3 + 1], zi = X[i * 3 + 2];
      for (let j = i + 1; j < T; j++) {
        const dx = xi - X[j * 3];
        const dy = yi - X[j * 3 + 1];
        const dz = zi - X[j * 3 + 2];
        const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
        D[i * T + j] = d;
        D[j * T + i] = d;
      }
    }
    const edgeIdx = state.edgeIdx || (state.edgeIdx = new Int32Array(T * T));
    edgeIdx.fill(-1);
    const edges = [];
    const tris = [];
    const band = Math.max(0.042 * dmax, 0.11 * eps, 1e-6);
    const epsCheck = eps + 1e-9;
    for (let i = 0; i < T; i++) {
      for (let j = i + 1; j < T; j++) {
        const d = D[i * T + j];
        if (d <= epsCheck) {
          const f = sstep(0, 1, clamp((eps - d) / band, 0, 1));
          const k = edges.length;
          edgeIdx[i * T + j] = k;
          edgeIdx[j * T + i] = k;
          edges.push({ a: i, b: j, d, fade: f });
        }
      }
    }
    for (let i = 0; i < T; i++) {
      for (let j = i + 1; j < T; j++) {
        const e1 = edgeIdx[i * T + j];
        if (e1 < 0) continue;
        for (let k = j + 1; k < T; k++) {
          const e2 = edgeIdx[i * T + k];
          if (e2 < 0) continue;
          const e3 = edgeIdx[j * T + k];
          if (e3 < 0) continue;
          const birth = Math.max(D[i * T + j], D[i * T + k], D[j * T + k]);
          const f = sstep(0, 1, clamp((eps - birth) / band, 0, 1));
          tris.push({ a: i, b: j, c: k, e1, e2, e3, birth, fade: f });
        }
      }
    }
    return { edges, tris };
  }

  function computeBetti(complex, T) {
    const n = T;
    const parent = new Int32Array(n);
    for (let i = 0; i < n; i++) parent[i] = i;
    const find = (a) => {
      while (parent[a] !== a) {
        parent[a] = parent[parent[a]];
        a = parent[a];
      }
      return a;
    };
    for (const e of complex.edges) {
      const ra = find(e.a), rb = find(e.b);
      if (ra !== rb) parent[rb] = ra;
    }
    let b0 = 0;
    for (let i = 0; i < n; i++) if (find(i) === i) b0++;
    const E = complex.edges.length;
    let rank = 0;
    if (E > 0 && complex.tris.length > 0) {
      const words = (E + 31) >> 5;
      const basis = new Array(E).fill(null);
      for (const tr of complex.tris) {
        const v = new Uint32Array(words);
        v[tr.e1 >>> 5] |= 1 << (tr.e1 & 31);
        v[tr.e2 >>> 5] |= 1 << (tr.e2 & 31);
        v[tr.e3 >>> 5] |= 1 << (tr.e3 & 31);
        while (true) {
          let pivot = -1;
          for (let w = words - 1; w >= 0; w--) {
            if (v[w]) {
              pivot = (w << 5) + (31 - Math.clz32(v[w]));
              break;
            }
          }
          if (pivot < 0) break;
          const base = basis[pivot];
          if (base) {
            for (let w = 0; w < words; w++) v[w] ^= base[w];
          } else {
            basis[pivot] = v;
            rank++;
            break;
          }
        }
      }
    }
    const b1 = Math.max(0, E - n + b0 - rank);
    return { b0, b1 };
  }

  function catmull(p0, p1, p2, p3, u) {
    const u2 = u * u;
    const u3 = u2 * u;
    return 0.5 * (
      2 * p1 +
      (-p0 + p2) * u +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * u3
    );
  }

  function interpolateCoords(pos) {
    const S = state.S;
    const T = state.T;
    const layers = state.layersCoords;
    const out = state.coords && state.coords.length === T * 3 ? state.coords : new Float32Array(T * 3);
    if (S === 1) {
      out.set(layers[0]);
      return out;
    }
    let i = Math.floor(pos);
    if (i > S - 2) i = S - 2;
    if (i < 0) i = 0;
    const u = clamp(pos - i, 0, 1);
    const i0 = Math.max(0, i - 1), i1 = i, i2 = Math.min(S - 1, i + 1), i3 = Math.min(S - 1, i + 2);
    const a = layers[i0], b = layers[i1], c = layers[i2], d = layers[i3];
    for (let k = 0; k < T * 3; k++) out[k] = catmull(a[k], b[k], c[k], d[k], u);
    return out;
  }

  function tidePointArr(X, i) {
    const x = X[i * 3], y = X[i * 3 + 1], z = X[i * 3 + 2];
    const tide = state.tideMix;
    if (tide <= 1e-4) return [x, y, z];
    const wing = sstep(0.05, 1.15, Math.abs(x));
    const time = state.time, phase = state.phase;
    return [
      x + tide * 0.018 * Math.cos(z * 2.0 + y * 1.3 + time * 0.45),
      y + tide * (0.026 + 0.075 * wing) * Math.sin(x * 2.2 + z * 1.7 + time * 0.85 + phase),
      z + tide * 0.035 * Math.sin(x * 1.5 - time * 0.55 + phase * 0.6),
    ];
  }

  function allocateRunBuffers() {
    const T = state.T;
    const maxEdges = (T * (T - 1)) / 2;
    const maxTris = (T * (T - 1) * (T - 2)) / 6;
    state.maxEdges = maxEdges;
    state.maxTris = maxTris;
    state.meshArray = new Float32Array(Math.max(1, maxTris * 3 * 7));
    state.lineArray = new Float32Array(Math.max(1, maxEdges * 6 * 14));
    state.pointArray = new Float32Array(Math.max(1, T * 7));
    state.dist = new Float32Array(T * T);
    state.edgeIdx = new Int32Array(T * T);
    state.meshCount = 0;
    state.lineCount = 0;
  }

  function uploadGeometry() {
    if (!state.complex) return;
    const { edges, tris } = state.complex;
    const T = state.T;
    state.meshCount = tris.length * 3;
    state.lineCount = edges.length * 6;
    state.counts.E = edges.length;
    state.counts.F = tris.length;
    const maxPairs = Math.max(1, (T * (T - 1)) / 2);
    state.counts.pct = Math.round((edges.length / maxPairs) * 100);
    const gl = state.gl;
    if (!gl || !state.buffers) return;
    const X = state.coords;
    const colors = state.tokenColors;
    const mesh = state.meshArray;
    let m = 0;
    for (let ti = 0; ti < tris.length; ti++) {
      const tr = tris[ti];
      const f = tr.fade;
      const ids = [tr.a, tr.b, tr.c];
      for (let q = 0; q < 3; q++) {
        const id = ids[q];
        const col = colors[id];
        mesh[m++] = X[id * 3];
        mesh[m++] = X[id * 3 + 1];
        mesh[m++] = X[id * 3 + 2];
        mesh[m++] = col[0];
        mesh[m++] = col[1];
        mesh[m++] = col[2];
        mesh[m++] = f;
      }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, state.buffers.mesh);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.subarray(0, m), gl.DYNAMIC_DRAW);

    const line = state.lineArray;
    let l = 0;
    for (let ei = 0; ei < edges.length; ei++) {
      const e = edges[ei];
      const ca = colors[e.a], cb = colors[e.b];
      const cr = (ca[0] + cb[0]) * 0.5;
      const cg = (ca[1] + cb[1]) * 0.5;
      const cbl = (ca[2] + cb[2]) * 0.5;
      const ax = X[e.a * 3], ay = X[e.a * 3 + 1], az = X[e.a * 3 + 2];
      const bx = X[e.b * 3], by = X[e.b * 3 + 1], bz = X[e.b * 3 + 2];
      const corners = [
        [0, -1], [0, 1], [1, 1],
        [0, -1], [1, 1], [1, -1],
      ];
      for (const [tt, side] of corners) {
        line[l++] = ax; line[l++] = ay; line[l++] = az;
        line[l++] = bx; line[l++] = by; line[l++] = bz;
        line[l++] = cr; line[l++] = cg; line[l++] = cbl;
        line[l++] = e.fade;
        line[l++] = tt;
        line[l++] = side;
        line[l++] = e.a;
        line[l++] = e.b;
      }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, state.buffers.line);
    gl.bufferData(gl.ARRAY_BUFFER, line.subarray(0, l), gl.DYNAMIC_DRAW);

    const pts = state.pointArray;
    let p = 0;
    for (let i = 0; i < T; i++) {
      const col = colors[i];
      pts[p++] = X[i * 3];
      pts[p++] = X[i * 3 + 1];
      pts[p++] = X[i * 3 + 2];
      pts[p++] = col[0];
      pts[p++] = col[1];
      pts[p++] = col[2];
      pts[p++] = i;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, state.buffers.point);
    gl.bufferData(gl.ARRAY_BUFFER, pts, gl.DYNAMIC_DRAW);

  }

  function setText(el, text) {
    if (el && el.textContent !== text) el.textContent = text;
  }

  function updateRangeFill(input) {
    const min = parseFloat(input.min || "0");
    const max = parseFloat(input.max || "1");
    const val = parseFloat(input.value || "0");
    const p = clamp(((val - min) / Math.max(max - min, 1e-9)) * 100, 0, 100);
    input.style.setProperty("--p", p.toFixed(1) + "%");
  }

  function updateCountsUI() {
    setText($("#triCount"), String(state.counts.F));
    setText($("#complexCounts"), `V ${state.T} · E ${state.counts.E} · F ${state.counts.F} · ${state.counts.pct} % Kanten`);
    const breath = state.toggles.breath ? " · atmet" : "";
    setText($("#epsReadout"), `ε ${fmt(state.epsEff, 3)} · ${state.counts.pct} % Kanten${breath}`);
  }

  function updateBettiUI() {
    setText($("#beta0"), String(state.beta.b0));
    setText($("#beta1"), String(state.beta.b1));
    setText($("#triCount"), String(state.counts.F));
    setText($("#complexCounts"), `V ${state.T} · E ${state.counts.E} · F ${state.counts.F} · ${state.counts.pct} % Kanten`);
    const breath = state.toggles.breath ? " · atmet" : "";
    setText($("#epsReadout"), `ε ${fmt(state.epsEff, 3)} · ${state.counts.pct} % Kanten${breath}`);
  }

  function rebuildGeometry(nowMs) {
    if (!state.data || !state.coords) return;
    const complex = buildComplex(state.coords, state.epsEff, state.dmax);
    state.complex = complex;
    uploadGeometry();
    const lag = state.T > 22 ? 110 : 42;
    if (state.forceBetti || nowMs - state.lastBetti > lag) {
      state.beta = computeBetti(complex, state.T);
      state.lastBetti = nowMs;
      state.forceBetti = false;
      updateBettiUI();
    } else {
      updateCountsUI();
    }
  }

  function buildLabelsDOM() {
    const wrap = $("#labels");
    wrap.innerHTML = "";
    state.labels = [];
    if (!state.data) return;
    const T = state.T;
    for (let i = 0; i < T; i++) {
      const el = document.createElement("div");
      el.className = "token-label";
      el.textContent = state.data.tokens[i].text;
      const col = state.tokenColors[i];
      el.style.setProperty("--c", cssRgb(col, 1));
      wrap.appendChild(el);
      state.labels.push(el);
    }
  }

  function updateOverlay(cam) {
    if (!state.data || !state.coords) return;
    const W = window.innerWidth, H = window.innerHeight;
    const T = state.T;
    const projected = state.projected;
    projected.length = 0;
    for (let i = 0; i < T; i++) {
      const p = tidePointArr(state.coords, i);
      projected.push(projectPoint(p[0], p[1], p[2], cam.vp, W, H));
    }
    let hover = -1;
    if (state.mouse.inside && !state.dragging) {
      let best = 26 * 26;
      for (let i = 0; i < T; i++) {
        const pr = projected[i];
        if (!pr) continue;
        const dx = pr.x - state.mouse.x;
        const dy = pr.y - state.mouse.y;
        const d2 = dx * dx + dy * dy;
        if (d2 < best) {
          best = d2;
          hover = i;
        }
      }
    }
    if (hover !== state.hover) {
      state.hover = hover;
      canvas.classList.toggle("is-hovering", hover >= 0 && !state.dragging);
    }
    const labelsOn = state.toggles.labels;
    const step = T > 22 ? Math.ceil(T / 18) : 1;
    for (let i = 0; i < T; i++) {
      const el = state.labels[i];
      if (!el) continue;
      const pr = projected[i];
      const isHover = i === state.hover;
      const show = labelsOn ? (T <= 22 || i % step === 0 || isHover) : isHover;
      if (!pr || !show || pr.x < -80 || pr.x > W + 80 || pr.y < -40 || pr.y > H + 40) {
        if (!el.classList.contains("is-hidden")) el.classList.add("is-hidden");
        continue;
      }
      el.classList.remove("is-hidden");
      el.classList.toggle("is-hovered", isHover);
      el.style.transform = `translate3d(${pr.x.toFixed(1)}px, ${pr.y.toFixed(1)}px, 0) translate(-50%, calc(-100% - 11px))`;
    }
  }

  function metricValues(def) {
    if (!state.data) return null;
    const arr = state.data.research[def.source];
    if (!Array.isArray(arr)) return null;
    return arr.map((v) => (v == null ? null : Number(v)));
  }

  function metricAvailable(def) {
    const vals = metricValues(def);
    return !!vals && vals.some((v) => v != null && Number.isFinite(v));
  }

  function setupMetricTabs() {
    const wrap = $("#metricTabs");
    wrap.innerHTML = "";
    for (const def of METRICS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "metric-tab";
      btn.dataset.metric = def.key;
      btn.setAttribute("role", "tab");
      btn.textContent = def.label;
      btn.addEventListener("click", () => selectMetric(def.key));
      wrap.appendChild(btn);
    }
    const wrapChart = $("#chartWrap");
    if (!$("#chartEmpty")) {
      const empty = document.createElement("div");
      empty.id = "chartEmpty";
      empty.className = "chart-empty";
      empty.hidden = true;
      empty.textContent = "Für diesen Lauf nicht verfügbar.";
      wrapChart.appendChild(empty);
    }
  }

  function updateMetricTabs() {
    $$(".metric-tab").forEach((btn) => {
      const def = METRIC_BY_KEY[btn.dataset.metric];
      const avail = metricAvailable(def);
      btn.disabled = !avail;
      btn.classList.toggle("is-active", btn.dataset.metric === state.metric);
      btn.setAttribute("aria-selected", btn.dataset.metric === state.metric ? "true" : "false");
      btn.title = avail ? def.title : `${def.title} · für diesen Lauf nicht verfügbar`;
    });
  }

  function ensurePreferredMetric() {
    if (!state.data) return;
    const avail = METRICS.filter((d) => metricAvailable(d));
    if (!avail.length) {
      state.metric = "intrinsic";
      return;
    }
    if (!avail.some((d) => d.key === state.metric)) state.metric = avail[0].key;
  }

  function selectMetric(key, force = false) {
    const def = METRIC_BY_KEY[key];
    if (!def) return;
    if (!metricAvailable(def)) return;
    if (!force && state.metric === key && state.chart) return;
    state.metric = key;
    updateMetricTabs();
    renderMetricChart();
    updateMetricReadout(true);
  }

  function renderMetricChart() {
    const svg = $("#metricChart");
    const empty = $("#chartEmpty");
    const wrap = $("#chartWrap");
    const def = METRIC_BY_KEY[state.metric] || METRICS[0];
    const vals = metricValues(def);
    if (!vals || !vals.some((v) => v != null && Number.isFinite(v))) {
      svg.hidden = true;
      if (empty) empty.hidden = false;
      state.chart = null;
      return;
    }
    svg.hidden = false;
    if (empty) empty.hidden = true;
    wrap.style.color = def.color;
    const S = vals.length;
    const W = Math.max(250, Math.round(wrap.clientWidth || 326));
    const H = 122;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("preserveAspectRatio", "none");
    const padL = 34, padR = 10, padT = 12, padB = 22;
    const x = (i) => padL + (S <= 1 ? 0.5 : i / (S - 1)) * (W - padL - padR);
    const finite = vals.filter((v) => v != null && Number.isFinite(v));
    let vmin = Math.min(...finite), vmax = Math.max(...finite);
    if (!Number.isFinite(vmin) || !Number.isFinite(vmax)) {
      vmin = 0;
      vmax = 1;
    }
    if (Math.abs(vmax - vmin) < 1e-9) {
      const pad = Math.max(0.25, Math.abs(vmax) * 0.12);
      vmin -= pad;
      vmax += pad;
    } else {
      const pad = (vmax - vmin) * 0.16;
      vmin -= pad;
      vmax += pad;
    }
    const y = (v) => padT + (1 - (v - vmin) / (vmax - vmin)) * (H - padT - padB);

    let linePath = "";
    let open = false;
    let segments = [];
    let currentSeg = [];
    const dots = [];
    for (let i = 0; i < S; i++) {
      const v = vals[i];
      if (v == null || !Number.isFinite(v)) {
        open = false;
        if (currentSeg.length > 1) segments.push(currentSeg);
        currentSeg = [];
        continue;
      }
      const px = x(i), py = y(v);
      linePath += `${open ? "L" : "M"}${px.toFixed(2)} ${py.toFixed(2)} `;
      open = true;
      currentSeg.push([px, py]);
      dots.push([i, px, py]);
    }
    if (currentSeg.length > 1) segments.push(currentSeg);

    let areas = "";
    const base = H - padB;
    for (const seg of segments) {
      const pts = [
        `${seg[0][0].toFixed(2)} ${base.toFixed(2)}`,
        ...seg.map((p) => `${p[0].toFixed(2)} ${p[1].toFixed(2)}`),
        `${seg[seg.length - 1][0].toFixed(2)} ${base.toFixed(2)}`,
      ];
      areas += `<polygon class="chart-area" points="${pts.join(" ")}"/>`;
    }

    const gridLines = [vmax, (vmin + vmax) / 2, vmin]
      .map((v) => `<line x1="${padL}" y1="${y(v).toFixed(2)}" x2="${W - padR}" y2="${y(v).toFixed(2)}"/>`)
      .join("");
    const yLabels = [
      `<text x="${padL - 6}" y="${(y(vmax) + 3).toFixed(2)}" text-anchor="end">${fmt(vmax, def.decimals)}</text>`,
      `<text x="${padL - 6}" y="${(y(vmin) + 3).toFixed(2)}" text-anchor="end">${fmt(vmin, def.decimals)}</text>`,
    ].join("");
    const mid = Math.floor((S - 1) / 2);
    const xLabels = [
      `<text x="${x(0).toFixed(2)}" y="${H - 5}" text-anchor="start">E</text>`,
      S > 2 ? `<text x="${x(mid).toFixed(2)}" y="${H - 5}" text-anchor="middle">${mid}</text>` : "",
      S > 1 ? `<text x="${x(S - 1).toFixed(2)}" y="${H - 5}" text-anchor="end">${S - 1}</text>` : "",
    ].join("");
    const dotHtml = dots
      .map(([i, px, py]) => `<circle class="chart-dot" data-i="${i}" cx="${px.toFixed(2)}" cy="${py.toFixed(2)}" r="2.2"/>`)
      .join("");

    svg.innerHTML = `
      <defs>
        <linearGradient id="chartFill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stop-color="${def.color}" stop-opacity="0.32"/>
          <stop offset="1" stop-color="${def.color}" stop-opacity="0.0"/>
        </linearGradient>
      </defs>
      <g class="chart-grid">${gridLines}</g>
      <g class="chart-area-group">${areas}</g>
      <path class="chart-line" d="${linePath.trim()}"/>
      <g class="chart-dots">${dotHtml}</g>
      <g class="chart-marker" id="chartMarker">
        <line class="chart-marker-line" x1="0" y1="${padT}" x2="0" y2="${base}"/>
        <circle class="chart-marker-dot" cx="0" cy="${base}" r="4"/>
      </g>
      <g class="chart-axis">${yLabels}${xLabels}</g>
    `;
    const marker = svg.querySelector("#chartMarker");
    state.chart = {
      def,
      vals,
      S,
      W,
      H,
      x,
      y,
      marker,
      markerLine: marker ? marker.querySelector("line") : null,
      markerDot: marker ? marker.querySelector("circle") : null,
      dots: Array.from(svg.querySelectorAll(".chart-dot")),
    };
    updateChartMarker(true);
  }

  function updateChartMarker(forceReadout = false) {
    const chart = state.chart;
    if (!chart || !state.data) return;
    const pos = clamp(state.layerPos, 0, chart.S - 1);
    const i0 = Math.floor(pos);
    const i1 = Math.min(chart.S - 1, i0 + 1);
    const u = pos - i0;
    let v0 = chart.vals[i0], v1 = chart.vals[i1];
    if (v0 == null || !Number.isFinite(v0)) v0 = v1;
    if (v1 == null || !Number.isFinite(v1)) v1 = v0;
    const px = chart.x(pos);
    const py = v0 == null ? chart.H - 22 : chart.y(lerp(v0, v1, u));
    if (chart.markerLine) {
      chart.markerLine.setAttribute("x1", px.toFixed(2));
      chart.markerLine.setAttribute("x2", px.toFixed(2));
    }
    if (chart.markerDot) {
      chart.markerDot.setAttribute("cx", px.toFixed(2));
      chart.markerDot.setAttribute("cy", py.toFixed(2));
    }
    const nearest = Math.round(pos);
    for (const dot of chart.dots) {
      dot.classList.toggle("is-current", Number(dot.dataset.i) === nearest);
    }
    if (forceReadout || nearest !== state.nearest) {
      state.nearest = nearest;
      updateMetricReadout();
      renderBarcode(nearest);
    }
  }

  function updateMetricReadout(force = false) {
    const def = METRIC_BY_KEY[state.metric] || METRICS[0];
    const vals = metricValues(def);
    const valueEl = $("#metricValue");
    const unitEl = $("#metricUnit");
    const subEl = $("#metricSub");
    const noteEl = $("#metricNote");
    if (!state.data || !vals) {
      setText(valueEl, "–");
      setText(unitEl, "");
      setText(subEl, "kein Lauf");
      setText(noteEl, def.note);
      return;
    }
    const nearest = clamp(Math.round(state.layerPos), 0, vals.length - 1);
    const v = vals[nearest];
    setText(valueEl, v == null || !Number.isFinite(v) ? "–" : fmt(v, def.decimals));
    setText(unitEl, def.unit);
    const layerName = state.data.layers[nearest] ? state.data.layers[nearest].name : `Schicht ${nearest}`;
    setText(subEl, `${layerName} · ${def.sub}`);
    if (force || noteEl.dataset.key !== def.key) {
      noteEl.dataset.key = def.key;
      setText(noteEl, def.note);
    }
  }

  function renderBarcode(nearest) {
    const wrap = $("#barcodeWrap");
    const box = $("#barcode");
    const label = wrap ? wrap.querySelector(".barcode-label") : null;
    if (!state.data || !state.data.research || !Array.isArray(state.data.research.h1_bars)) {
      if (wrap) wrap.hidden = true;
      return;
    }
    const show = state.metric === "h1";
    if (wrap) wrap.hidden = !show;
    if (!show || !box) return;
    const raw = state.data.research.h1_bars[nearest] || [];
    const dmax = state.dmax || 1;
    const minLen = dmax * 0.002;
    let bars = raw
      .map(([b, d]) => ({ b: Number(b), d: Number(d), len: Number(d) - Number(b) }))
      .filter((x) => Number.isFinite(x.b) && Number.isFinite(x.d) && x.len > minLen);
    const total = bars.length;
    bars.sort((a, b) => b.len - a.len);
    bars = bars.slice(0, 90);
    bars.sort((a, b) => a.b - b.b);
    const lanes = [];
    for (const bar of bars) {
      let lane = lanes.findIndex((end) => bar.b >= end - 1e-7);
      if (lane < 0) {
        lane = lanes.length;
        lanes.push(0);
      }
      lanes[lane] = bar.d;
      bar.lane = lane;
    }
    const laneCount = Math.max(1, lanes.length);
    const laneH = Math.min(5, 30 / laneCount);
    const barH = Math.max(1.2, laneH - 1.2);
    if (!bars.length) {
      box.innerHTML = `<div class="micro-copy" style="padding-top:4px">Keine endlichen H₁-Bars in dieser Schicht.</div>`;
    } else {
      box.innerHTML = bars
        .map((bar) => {
          const left = clamp((bar.b / dmax) * 100, 0, 100);
          const width = clamp((bar.len / dmax) * 100, 0.6, 100 - left);
          const top = bar.lane * laneH;
          return `<div class="barcode-bar" style="left:${left.toFixed(2)}%;width:${width.toFixed(2)}%;top:${top.toFixed(2)}px;height:${barH.toFixed(2)}px"></div>`;
        })
        .join("");
    }
    if (label) {
      const suffix = total > 90 ? ` · 90 längste von ${total}` : ` · ${total} Balken`;
      label.textContent = `H₁-Barcode · aktuelle Schicht · volle Filtration${suffix}`;
    }
  }

  function renderNextToken() {
    const body = $("#nextTokenBody");
    const meta = $("#nextMeta");
    if (!body) return;
    const nt = state.data ? state.data.nextToken : null;
    if (!nt || !Array.isArray(nt.top)) {
      setText(meta, state.data && state.data.source === "synthetic" ? "Kontrollfall" : "Logits · letzte Schicht");
      body.innerHTML = `<div class="notice">${
        state.data && state.data.source === "synthetic"
          ? "Der synthetische Kontrollfall hat kein Sprachmodell und damit keine Tokenverteilung. Wähle ein echtes Modell für den Nächste-Token-Readout."
          : "Für dieses Modell konnte keine Tokenverteilung gelesen werden."
      }</div>`;
      return;
    }
    setText(meta, "Logits · letzte Schicht");
    const top1 = Math.max(1e-6, Number(nt.top[0].p) || 1e-6);
    const rows = nt.top
      .map((item) => {
        const pct = (Number(item.p) * 100).toFixed(2).replace(".", ",");
        const rel = clamp((Number(item.p) / top1) * 100, 2, 100);
        return `<div class="token-bar-row">
          <span class="token-bar-name" title="${esc(item.token)}">${esc(item.token)}</span>
          <div class="token-bar-track"><span class="token-bar-fill" data-w="${rel.toFixed(1)}"></span></div>
          <span class="token-bar-pct">${pct} %</span>
        </div>`;
      })
      .join("");
    body.innerHTML = `<div class="entropy-pill"><span>Entropie</span><strong>${fmt(nt.entropy, 2)} nats</strong></div><div class="token-bars">${rows}</div>`;
    requestAnimationFrame(() => {
      $$(".token-bar-fill", body).forEach((el) => {
        el.style.width = `${el.dataset.w}%`;
      });
    });
  }

  function renderCitations() {
    const list = $("#litList");
    if (!list) return;
    list.innerHTML = (BOOT.citations || [])
      .map(
        (c) => `<a class="lit-card" href="${esc(c.url)}" target="_blank" rel="noopener noreferrer">
          <div class="lit-meta"><span class="lit-tag">${esc(c.tag)}</span><span>${esc(c.authors)} · ${esc(c.year)}</span></div>
          <div class="lit-title">${esc(c.title)}</div>
          <div class="lit-finding">${esc(c.finding)}</div>
        </a>`
      )
      .join("");
  }

  const modelById = (id) => (BOOT.models || []).find((m) => m.id === id) || null;
  const reductionById = (id) => (BOOT.reductions || []).find((r) => r.id === id) || null;

  const numpyModelSupported = (m) =>
    !!m && !m.synthetic && (m.id === "gpt2" || m.id === "distilgpt2" || String(m.id).startsWith("roneneldan/TinyStories"));

  function modelOptionText(m) {
    if (m.synthetic) return `${m.label} · ohne Gewichte`;
    let suffix = ` · ${m.params} · ${m.layers}L`;
    if (BOOT.demoMode) suffix += " · Demo";
    else if (BOOT.numpyMode && !numpyModelSupported(m)) suffix += " · braucht PyTorch";
    return `${m.label}${suffix}`;
  }

  function updateModelNote() {
    const m = modelById($("#modelSelect").value);
    if (!m) return;
    let note = m.note;
    if (BOOT.demoMode && !m.synthetic) {
      note = "Demo-Modus: nur der synthetische Kontrollfall ist verfügbar. Starte ohne --demo für echte Modelle.";
    } else if (BOOT.numpyMode && !m.synthetic && !numpyModelSupported(m)) {
      note = "NumPy-Fallback aktiv – dieses Modell braucht PyTorch. Verfügbar sind hier GPT-2, DistilGPT-2 und TinyStories (GPT-Neo).";
    }
    setText($("#modelNote"), note);
  }

  function updateReductionNote() {
    const r = reductionById($("#reductionSelect").value);
    if (r) setText($("#reductionNote"), r.note);
  }

  function populateStaticUI() {
    const ms = $("#modelSelect");
    ms.innerHTML = "";
    for (const m of BOOT.models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = modelOptionText(m);
      if ((BOOT.demoMode && !m.synthetic) || (BOOT.numpyMode && !m.synthetic && !numpyModelSupported(m))) {
        opt.disabled = true;
      }
      ms.appendChild(opt);
    }
    const preferredModel = BOOT.demoMode
      ? "synthetic"
      : modelById(BOOT.defaults.model)
        ? BOOT.defaults.model
        : BOOT.models[0].id;
    ms.value = preferredModel;

    const rs = $("#reductionSelect");
    rs.innerHTML = "";
    for (const r of BOOT.reductions) {
      const opt = document.createElement("option");
      opt.value = r.id;
      opt.textContent = r.label;
      rs.appendChild(opt);
    }
    rs.value = reductionById(BOOT.defaults.reduction) ? BOOT.defaults.reduction : BOOT.reductions[0].id;

    $("#promptInput").value = BOOT.defaults.prompt;
    $("#seedInput").value = BOOT.defaults.seed;

    const chips = $("#promptChips");
    chips.innerHTML = "";
    for (const prompt of BOOT.chips || []) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "prompt-chip";
      const words = prompt.replace(/[.,;:!?]$/, "").split(" ");
      btn.textContent = words.slice(0, 4).join(" ") + (words.length > 4 ? " …" : "");
      btn.title = prompt;
      btn.addEventListener("click", () => {
        $("#promptInput").value = prompt;
        maybeAutoRunSynthetic();
      });
      chips.appendChild(btn);
    }

    renderCitations();
    setupMetricTabs();
    updateModelNote();
    updateReductionNote();
    $$("#toggleRow .chip-toggle").forEach((btn) => {
      const on = !!state.toggles[btn.dataset.toggle];
      btn.classList.toggle("is-on", on);
      btn.setAttribute("aria-pressed", on ? "true" : "false");
    });
  }

  function clearLoaderTimers() {
    if (state.loaderTimer) {
      clearInterval(state.loaderTimer);
      state.loaderTimer = null;
    }
    if (state.loaderHideTimer) {
      clearTimeout(state.loaderHideTimer);
      state.loaderHideTimer = null;
    }
  }

  function updateLoaderProgress(p) {
    if (!p) return;
    const loader = $("#loader");
    if (typeof p.progress === "number" && Number.isFinite(p.progress)) {
      loader.style.setProperty("--loader-p", `${clamp(p.progress, 0, 1) * 100}%`);
    }
    if (p.message) setText($("#loaderMsg"), p.message);
    if (p.detail) setText($("#loaderNote"), p.detail);
  }

  function showLoader(opts = {}) {
    clearLoaderTimers();
    const loader = $("#loader");
    loader.hidden = false;
    loader.classList.remove("is-leaving");
    loader.classList.add("is-determinate");
    loader.style.setProperty("--loader-p", "4%");
    setText($("#loaderEyebrow"), opts.eyebrow || "MANTA · webt");
    setText($("#loaderTitle"), opts.title || "Geometrie wird gewoben");
    setText($("#loaderMsg"), opts.initialMessage || "Anfrage wird gesendet …");
    setText($("#loaderNote"), opts.note || "");
  }

  function hideLoader() {
    clearLoaderTimers();
    const loader = $("#loader");
    loader.classList.add("is-leaving");
    state.loaderHideTimer = setTimeout(() => {
      loader.hidden = true;
      loader.classList.remove("is-leaving");
      state.loaderHideTimer = null;
    }, 420);
  }

  function showToast(message, type = "error", timeout = 12000) {
    const toast = $("#toast");
    toast.textContent = message;
    toast.classList.toggle("is-info", type === "info");
    toast.classList.add("is-visible");
    if (state.toastTimer) clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => {
      toast.classList.remove("is-visible");
      state.toastTimer = null;
    }, timeout);
  }

  function setAnalyzeBalance() {
    const btn = $("#analyzeBtn");
    const busy = state.loading || state.reprojecting;
    btn.disabled = busy;
    btn.classList.toggle("is-loading", state.loading);
    setText($(".analyze-label", btn), state.loading ? "Geometrie entsteht …" : "Geometrie analysieren");
  }

  function layerNameAt(i) {
    const L = state.data && state.data.layers[i];
    return L ? L.name : `Schicht ${i}`;
  }

  function updatePlayButton() {
    const btn = $("#playBtn");
    if (!btn) return;
    btn.classList.toggle("is-playing", state.playing);
    btn.setAttribute("aria-label", state.playing ? "Pause" : "Play");
    btn.title = state.playing ? "Pause (Leertaste)" : "Play (Leertaste)";
  }

  function updateTogglesUI() {
    $$("#toggleRow .chip-toggle").forEach((btn) => {
      const on = !!state.toggles[btn.dataset.toggle];
      btn.classList.toggle("is-on", on);
      btn.setAttribute("aria-pressed", on ? "true" : "false");
    });
  }

  function setEpsPresetActive(name) {
    $$("#epsPresets button").forEach((b) => b.classList.toggle("is-active", b.dataset.eps === name));
  }

  function syncEpsPresetFromValue() {
    const q = state.data && state.data.geometry ? state.data.geometry.epsQuantiles : null;
    if (!q) return;
    let best = null, bestDiff = 0.012;
    for (const key of Object.keys(q)) {
      const diff = Math.abs(state.epsNorm - Number(q[key]));
      if (diff < bestDiff) {
        bestDiff = diff;
        best = key;
      }
    }
    setEpsPresetActive(best);
  }

  function buildTicks() {
    const wrap = $("#layerTicks");
    wrap.innerHTML = "";
    const S = state.S;
    if (!S) return;
    const labelEvery = S <= 16 ? 1 : 5;
    for (let i = 0; i < S; i++) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tick";
      btn.dataset.index = String(i);
      btn.style.left = `${S > 1 ? (i / (S - 1)) * 100 : 50}%`;
      btn.title = layerNameAt(i);
      btn.setAttribute("aria-label", layerNameAt(i));
      const showLabel = i === 0 || i === S - 1 || i % labelEvery === 0;
      if (showLabel) {
        const span = document.createElement("span");
        span.className = "tick-label";
        span.textContent = i === 0 ? "E" : String(i);
        btn.appendChild(span);
      }
      btn.addEventListener("click", () => {
        state.playing = false;
        state.hold = 0;
        state.layerPos = i;
        state.forceGeom = true;
        state.forceBetti = true;
        updatePlayButton();
        updateStageUI(true);
      });
      wrap.appendChild(btn);
    }
  }

  function stageEyebrow(data) {
    const name = data.model && data.model.name ? data.model.name.toUpperCase() : "MODELL";
    if (data.source === "synthetic") {
      return data.preview ? "VORSCHAU · SYNTHETISCHER KONTROLLFALL" : "KONTROLLFALL · SYNTHETISCH";
    }
    return `PRÄPARAT · ${name}`;
  }

  function sourceLine(data) {
    const isNumpy = !!(data.model && data.model.backend && String(data.model.backend).startsWith("numpy"));
    const backend = isNumpy ? " · NumPy-Fallback" : "";
    if (data.source === "synthetic") {
      return data.preview
        ? "Vorschau · synthetischer Kontrollfall · keine Modellgewichte geladen"
        : "Synthetischer Kontrollfall · deterministisch aus Seed und Prompt";
    }
    return `Echtes Sprachmodell · ${data.model.name} · ${data.model.layers} Schichten · ${data.model.hidden}d${backend}`;
  }

  function fillRunFacts(data) {
    const facts = [];
    if (data.preview) facts.push(`<span class="fact-pill">Vorschau</span>`);
    if (data.source === "llm") {
      facts.push(`<span class="fact-pill"><strong>${esc(data.model.params)}</strong> Parameter</span>`);
    }
    facts.push(`<span class="fact-pill"><strong>${state.S}</strong> Ebenen</span>`);
    facts.push(`<span class="fact-pill"><strong>${data.model.hidden}</strong> d</span>`);
    facts.push(`<span class="fact-pill"><strong>${state.T}</strong> Tokens</span>`);
    facts.push(`<span class="fact-pill">${data.elapsedMs} ms</span>`);
    if (data.model.backend && String(data.model.backend).startsWith("numpy")) {
      facts.push(`<span class="fact-pill">${data.model.backend === "numpy-gptneo" ? "NumPy-GPT-Neo" : "NumPy-GPT-2"}</span>`);
    }
    if (data.truncated) facts.push(`<span class="fact-pill warn">auf ${BOOT.maxTokens} Tokens gekürzt</span>`);
    if (data.geometry && data.geometry.fallbackLayers && data.geometry.fallbackLayers.length) {
      facts.push(`<span class="fact-pill warn">${data.geometry.fallbackLayers.length}× PCA-Fallback</span>`);
    }
    $("#runFacts").innerHTML = facts.join("");
  }

  function updateStageUI(force = false) {
    if (!state.data) return;
    const S = state.S;
    if (!S) return;
    const pos = clamp(state.layerPos, 0, S - 1);
    let i = Math.floor(pos);
    if (i >= S - 1) i = S - 1;
    const u = i >= S - 1 ? 0 : clamp(pos - i, 0, 1);
    const nearest = clamp(Math.round(pos), 0, S - 1);
    const a = layerNameAt(i);
    let title = a;
    let readout = a;
    let pct = 0;
    if (i < S - 1 && u >= 0.015) {
      const b = layerNameAt(i + 1);
      title = `${a} → ${b}`;
      readout = `${a} → ${b}`;
      pct = Math.round(u * 100);
    } else if (i === S - 1) {
      title = a;
      readout = a;
      pct = 0;
    }
    const key = `${title}|${pct}|${nearest}|${state.playing}|${S}`;
    if (!force && key === state.lastStageKey) return;
    state.lastStageKey = key;
    setText($("#stageEyebrow"), stageEyebrow(state.data));
    setText($("#stageTitle"), title);
    setText($("#stageSub"), `${S} Ebenen · Morph ${pct} % · Zentrum fixiert`);
    setText($("#layerReadout"), state.playing ? readout : `${readout} · pausiert`);
    setText($("#morphPct"), `${pct} %`);
    const layerSlider = $("#layerSlider");
    const val = S > 1 ? pos / (S - 1) : 0;
    if (Math.abs(parseFloat(layerSlider.value) - val) > 0.0005) layerSlider.value = val.toFixed(4);
    updateRangeFill(layerSlider);
    $$("#layerTicks .tick").forEach((t) => t.classList.toggle("is-active", Number(t.dataset.index) === nearest));
    updateChartMarker();
  }

  function applyRun(data, opts = {}) {
    const keepView = !!opts.keepView;
    state.data = data;
    state.S = data.layers.length;
    state.T = data.tokens.length;
    state.dmax = Math.max(1e-6, Number(data.geometry.dmax) || 1);
    state.layersCoords = data.layers.map((layer) => {
      const arr = new Float32Array(state.T * 3);
      for (let t = 0; t < state.T; t++) {
        const c = layer.coords[t];
        arr[t * 3] = c[0];
        arr[t * 3 + 1] = c[1];
        arr[t * 3 + 2] = c[2];
      }
      return arr;
    });
    state.tokenColors = data.tokens.map((_, i) => tokenColor(state.T <= 1 ? 0.5 : i / (state.T - 1)));
    state.coords = null;
    state.complex = null;
    state.epsNorm = clamp(Number(data.geometry.epsDefaultNorm) || 0.5, 0, 1);
    state.epsBase = state.epsNorm * state.dmax;
    state.epsEff = state.epsBase;
    const epsSlider = $("#epsSlider");
    epsSlider.value = state.epsNorm.toFixed(4);
    updateRangeFill(epsSlider);
    syncEpsPresetFromValue();

    if (!keepView) {
      state.layerPos = 0;
      state.direction = 1;
      state.hold = 0;
      state.playing = !reduceMotion;
      state.hover = -1;
      state.phase = ((Number(data.seed) || 0) % 997) * 0.013 + 0.4;
      const cam = state.camera;
      cam.yaw = 0.62;
      cam.targetYaw = 0.62;
      cam.pitch = -0.12;
      cam.targetPitch = -0.12;
      refreshBaseDist(false);
      cam.targetDist = cam.baseDist;
      cam.dist = cam.baseDist;
      state.tideMix = state.toggles.tide ? 1 : 0;
    } else {
      state.phase = ((Number(data.seed) || 0) % 997) * 0.013 + 0.4;
      refreshBaseDist(true);
    }

    allocateRunBuffers();
    buildLabelsDOM();
    buildTicks();
    updatePlayButton();
    updateTogglesUI();
    fillRunFacts(data);
    setText($("#sourceLine"), sourceLine(data));
    ensurePreferredMetric();
    updateMetricTabs();
    renderMetricChart();
    state.nearest = -1;
    updateMetricReadout(true);
    updateStageUI(true);
    renderNextToken();
    resizeGL();
    state.forceGeom = true;
    state.forceBetti = true;
    state.lastStageKey = "";
  }

  function getForm() {
    let seed = parseInt($("#seedInput").value, 10);
    if (!Number.isFinite(seed)) seed = Number(BOOT.defaults.seed) || 42;
    seed = ((seed % 2147483647) + 2147483647) % 2147483647;
    let prompt = normalizePrompt($("#promptInput").value);
    if (!prompt) {
      prompt = BOOT.prompts[seed % BOOT.prompts.length];
      $("#promptInput").value = prompt;
    }
    return {
      model: $("#modelSelect").value,
      prompt,
      seed,
      reduction: $("#reductionSelect").value,
    };
  }

  function formMatchesRun(ignoreReduction = false) {
    if (!state.data || state.data.source !== "llm" || state.data.preview) return false;
    const form = {
      model: $("#modelSelect").value,
      prompt: normalizePrompt($("#promptInput").value) || BOOT.prompts[Number($("#seedInput").value) % BOOT.prompts.length],
      seed: parseInt($("#seedInput").value, 10),
      reduction: $("#reductionSelect").value,
    };
    if (!Number.isFinite(form.seed)) form.seed = Number(BOOT.defaults.seed) || 42;
    return (
      state.data.model.id === form.model &&
      state.data.prompt === form.prompt &&
      Number(state.data.seed) === form.seed &&
      (ignoreReduction || state.data.reduction === form.reduction)
    );
  }

  function loaderCopyFor(modelId, preview) {
    const m = modelById(modelId);
    if (modelId === "synthetic") {
      return {
        eyebrow: "MANTA · Kontrollfall",
        title: preview ? "Vorschau wird gewoben" : "Kontrollfall wird gewoben",
        initialMessage: "Erzeuge synthetische Embeddings aus Seed und Prompt …",
        note: "Synthetisch · deterministisch aus Seed + Prompt · kein Download",
      };
    }
    const cached = !!(state.data && state.data.source === "llm" && state.data.model.id === modelId);
    const label = m ? m.label : modelId;
    const params = m ? m.params : "?";
    return {
      eyebrow: "MANTA · Modelllauf",
      title: "Geometrie wird gewoben",
      initialMessage: cached
        ? "Tokenisiere den Satz und starte den Forward-Pass …"
        : "Lade Tokenizer und Modellgewichte – der erste Lauf kann etwas dauern …",
      note: cached
        ? "Modell ist bereits im Speicher – Forward-Pass, Projektion und Topologie laufen jetzt."
        : `Erster Lauf lädt ${label} (${params} Parameter) von Hugging Face – danach bleibt das Modell im Speicher.`,
    };
  }

  async function readJsonResponse(res) {
    let data = null;
    try {
      data = await res.json();
    } catch (err) {
      throw new Error(`Server antwortete ohne gültiges JSON (HTTP ${res.status}).`);
    }
    if (!res.ok) throw new Error((data && data.error) || `Anfrage fehlgeschlagen (HTTP ${res.status}).`);
    return data;
  }

  async function runAnalysis(opts = {}) {
    if (state.loading) return false;
    const form = getForm();
    const modelId = opts.model || form.model;
    const preview = !!opts.preview;
    const prompt = opts.prompt || form.prompt;
    const seed = opts.seed != null ? opts.seed : form.seed;
    const reduction = opts.reduction || form.reduction;
    state.loading = true;
    setAnalyzeBalance();
    showLoader(loaderCopyFor(modelId, preview));
    const clientId = "c" + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
    const pollTimer = setInterval(async () => {
      try {
        const pres = await fetch(`/api/progress?clientId=${encodeURIComponent(clientId)}`, { cache: "no-store" });
        if (!pres.ok) return;
        const progress = await pres.json();
        if (progress && progress.clientId === clientId) updateLoaderProgress(progress);
      } catch (err) {
        void err;
      }
    }, 220);
    try {
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: modelId, prompt, seed, reduction, preview, clientId }),
      });
      const data = await readJsonResponse(res);
      applyRun(data, { keepView: false });
      hideLoader();
      state.previewLoaded = true;
      return true;
    } catch (err) {
      hideLoader();
      showToast(err && err.message ? err.message : String(err), "error");
      return false;
    } finally {
      clearInterval(pollTimer);
      state.loading = false;
      setAnalyzeBalance();
    }
  }

  async function reproject(newReduction, trigger) {
    if (!state.data || state.reprojecting || state.loading) return false;
    if (state.data.source !== "llm" || !formMatchesRun(true)) return false;
    state.reprojecting = true;
    setAnalyzeBalance();
    const runId = state.data.runId;
    const seed = getForm().seed;
    try {
      const res = await fetch("/api/reproject", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ runId, reduction: newReduction, seed }),
      });
      const data = await readJsonResponse(res);
      applyRun(data, { keepView: true });
      return true;
    } catch (err) {
      const current = state.data ? state.data.reduction : BOOT.defaults.reduction;
      $("#reductionSelect").value = current;
      updateReductionNote();
      showToast((err && err.message ? err.message : String(err)) + " Die Projektion bleibt unverändert.", "error");
      return false;
    } finally {
      state.reprojecting = false;
      setAnalyzeBalance();
      void trigger;
    }
  }

  function maybeAutoRunSynthetic() {
    if ($("#modelSelect").value === "synthetic") return runAnalysis({ preview: false });
    return Promise.resolve(false);
  }

  function handleRoll() {
    const s = Math.floor(Math.random() * 1000000);
    $("#seedInput").value = String(s);
    $("#promptInput").value = BOOT.prompts[s % BOOT.prompts.length];
    if ($("#modelSelect").value === "synthetic") runAnalysis({ preview: false });
  }

  function handlePromptFromSeed() {
    let seed = parseInt($("#seedInput").value, 10);
    if (!Number.isFinite(seed)) seed = Number(BOOT.defaults.seed) || 42;
    seed = ((seed % 2147483647) + 2147483647) % 2147483647;
    $("#seedInput").value = String(seed);
    $("#promptInput").value = BOOT.prompts[seed % BOOT.prompts.length];
    if ($("#modelSelect").value === "synthetic") {
      runAnalysis({ preview: false });
    } else {
      showToast("Prompt aus Seed gesetzt – Analyse startet mit Klick auf „Geometrie analysieren“.", "info", 4500);
    }
  }

  function handleReductionChange() {
    updateReductionNote();
    if ($("#modelSelect").value === "synthetic") {
      runAnalysis({ preview: false });
      return;
    }
    if (state.data && state.data.source === "llm" && formMatchesRun(true)) {
      reproject($("#reductionSelect").value);
    }
  }

  function togglePlay() {
    if (!state.data) return;
    if (!state.playing && state.layerPos >= state.S - 1 - 1e-4) {
      state.layerPos = 0;
      state.direction = 1;
      state.forceGeom = true;
      state.forceBetti = true;
      state.playing = true;
    } else {
      state.playing = !state.playing;
    }
    state.hold = 0;
    updatePlayButton();
    updateStageUI(true);
  }

  function stepLayer(delta) {
    if (!state.data) return;
    state.playing = false;
    const target = clamp(Math.round(state.layerPos) + delta, 0, state.S - 1);
    state.layerPos = target;
    state.hold = 0;
    state.forceBetti = true;
    updatePlayButton();
    updateStageUI(true);
  }

  function resetCamera() {
    const cam = state.camera;
    cam.targetYaw = 0.62;
    cam.targetPitch = -0.12;
    cam.targetDist = cam.baseDist;
    state.orbitPauseUntil = state.time + 2.5;
  }

  function closePanels() {
    $$(".panel").forEach((p) => p.classList.remove("is-open"));
    $$(".drawer-btn").forEach((b) => {
      b.classList.remove("is-active");
      b.setAttribute("aria-expanded", "false");
    });
  }

  function togglePanel(panelId, buttonId) {
    const panel = document.getElementById(panelId);
    const btn = document.getElementById(buttonId);
    if (!panel || !btn) return;
    const willOpen = !panel.classList.contains("is-open");
    closePanels();
    if (willOpen) {
      panel.classList.add("is-open");
      btn.classList.add("is-active");
      btn.setAttribute("aria-expanded", "true");
    }
  }

  function setEpsFromPreset(name) {
    if (!state.data) return;
    const q = state.data.geometry.epsQuantiles || {};
    if (q[name] == null) return;
    state.epsNorm = clamp(Number(q[name]), 0, 1);
    state.epsBase = state.epsNorm * state.dmax;
    const slider = $("#epsSlider");
    slider.value = state.epsNorm.toFixed(4);
    updateRangeFill(slider);
    setEpsPresetActive(name);
    state.forceGeom = true;
    state.forceBetti = true;
  }

  function bindCanvasEvents() {
    canvas.addEventListener("pointerdown", (e) => {
      if (window.innerWidth <= 1180) closePanels();
      try {
        canvas.setPointerCapture(e.pointerId);
      } catch (err) {
        void err;
      }
      state.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      state.orbitPauseUntil = state.time + 3.5;
      state.mouse.x = e.clientX;
      state.mouse.y = e.clientY;
      state.mouse.inside = true;
      if (state.pointers.size === 1) {
        state.dragging = true;
        state.dragMoved = 0;
        state.lastX = e.clientX;
        state.lastY = e.clientY;
        canvas.classList.add("is-dragging");
        canvas.classList.remove("is-hovering");
      } else if (state.pointers.size === 2) {
        const pts = Array.from(state.pointers.values());
        state.pinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        state.dragging = false;
        canvas.classList.remove("is-dragging");
      }
    });

    canvas.addEventListener("pointermove", (e) => {
      state.mouse.x = e.clientX;
      state.mouse.y = e.clientY;
      state.mouse.inside = true;
      if (state.pointers.has(e.pointerId)) {
        state.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      }
      if (state.pointers.size >= 2) {
        const pts = Array.from(state.pointers.values());
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (state.pinchDist > 0) {
          const delta = dist - state.pinchDist;
          const cam = state.camera;
          cam.targetDist = clamp(cam.targetDist * Math.exp(-delta * 0.006), cam.baseDist * 0.36, cam.baseDist * 2.6);
          state.orbitPauseUntil = state.time + 2.0;
        }
        state.pinchDist = dist;
        return;
      }
      if (state.dragging) {
        const dx = e.clientX - state.lastX;
        const dy = e.clientY - state.lastY;
        state.lastX = e.clientX;
        state.lastY = e.clientY;
        state.dragMoved += Math.abs(dx) + Math.abs(dy);
        const cam = state.camera;
        cam.targetYaw -= dx * 0.0052;
        cam.targetPitch = clamp(cam.targetPitch + dy * 0.0045, -1.25, 1.25);
        state.orbitPauseUntil = state.time + 3.0;
      }
    });

    const endPointer = (e) => {
      state.pointers.delete(e.pointerId);
      if (state.pointers.size === 0) {
        state.dragging = false;
        state.pinchDist = 0;
        canvas.classList.remove("is-dragging");
        state.orbitPauseUntil = state.time + 2.2;
      } else if (state.pointers.size === 1) {
        const remaining = Array.from(state.pointers.values())[0];
        state.lastX = remaining.x;
        state.lastY = remaining.y;
        state.dragging = true;
        state.pinchDist = 0;
        canvas.classList.add("is-dragging");
      }
    };
    canvas.addEventListener("pointerup", endPointer);
    canvas.addEventListener("pointercancel", endPointer);
    canvas.addEventListener("pointerleave", () => {
      if (!state.dragging) state.mouse.inside = false;
    });
    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        if (!state.data) return;
        const cam = state.camera;
        cam.targetDist = clamp(
          cam.targetDist * Math.exp(e.deltaY * 0.00105),
          cam.baseDist * 0.36,
          cam.baseDist * 2.6
        );
        state.orbitPauseUntil = state.time + 1.6;
      },
      { passive: false }
    );
    canvas.addEventListener("dblclick", (e) => {
      e.preventDefault();
      resetCamera();
    });
  }

  function bindUIEvents() {
    $("#analyzeBtn").addEventListener("click", () => runAnalysis({ preview: false }));
    $("#rollBtn").addEventListener("click", handleRoll);
    $("#promptFromSeed").addEventListener("click", handlePromptFromSeed);
    $("#modelSelect").addEventListener("change", () => {
      updateModelNote();
      if ($("#modelSelect").value === "synthetic") runAnalysis({ preview: false });
    });
    $("#reductionSelect").addEventListener("change", handleReductionChange);
    $("#seedInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        runAnalysis({ preview: false });
      }
    });
    $("#promptInput").addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        runAnalysis({ preview: false });
      }
    });
    $("#playBtn").addEventListener("click", togglePlay);
    $("#exportBtn").addEventListener("click", (e) => {
      e.stopPropagation();
      toggleExportMenu();
    });
    $("#exportVideoBtn").addEventListener("click", () => {
      closeExportMenu();
      exportVideo();
    });
    $("#exportGifBtn").addEventListener("click", () => {
      closeExportMenu();
      exportGif();
    });
    document.addEventListener("click", (e) => {
      if (!e.target.closest("#exportMenu") && !e.target.closest("#exportBtn")) closeExportMenu();
    });
    const speeds = [0.5, 1, 2];
    $("#speedBtn").addEventListener("click", () => {
      const idx = speeds.indexOf(state.speed);
      state.speed = speeds[(idx + 1) % speeds.length];
      setText($("#speedBtn"), `${String(state.speed).replace(".", ",")}×`);
    });
    $("#layerSlider").addEventListener("input", (e) => {
      if (!state.data) return;
      state.playing = false;
      state.hold = 0;
      state.layerPos = clamp(parseFloat(e.target.value), 0, 1) * (state.S - 1);
      state.forceGeom = true;
      state.forceBetti = true;
      updatePlayButton();
      updateStageUI(true);
    });
    $("#epsSlider").addEventListener("input", (e) => {
      if (!state.data) return;
      state.epsNorm = clamp(parseFloat(e.target.value), 0, 1);
      state.epsBase = state.epsNorm * state.dmax;
      updateRangeFill(e.target);
      syncEpsPresetFromValue();
      state.forceGeom = true;
      state.forceBetti = true;
    });
    $("#epsPresets").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-eps]");
      if (btn) setEpsFromPreset(btn.dataset.eps);
    });
    $("#toggleRow").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-toggle]");
      if (!btn) return;
      const key = btn.dataset.toggle;
      state.toggles[key] = !state.toggles[key];
      updateTogglesUI();
      if (key === "breath") {
        state.forceGeom = true;
        state.forceBetti = true;
        updateCountsUI();
      }
    });
    $("#toast").addEventListener("click", () => {
      $("#toast").classList.remove("is-visible");
    });
    $("#toggleLeft").addEventListener("click", () => togglePanel("leftPanel", "toggleLeft"));
    $("#toggleRight").addEventListener("click", () => togglePanel("rightPanel", "toggleRight"));
    $$("[data-close-panel]").forEach((btn) => btn.addEventListener("click", closePanels));

    document.addEventListener("keydown", (e) => {
      const tag = (e.target && e.target.tagName ? e.target.tagName : "").toLowerCase();
      const typing = tag === "textarea" || tag === "input" || tag === "select" || (e.target && e.target.isContentEditable);
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        runAnalysis({ preview: false });
        return;
      }
      if (typing) return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePlay();
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        stepLayer(1);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepLayer(-1);
      } else if (e.key.toLowerCase() === "r") {
        handleRoll();
      } else if (e.key.toLowerCase() === "g") {
        toggleExportMenu();
      } else if (e.key === "0") {
        resetCamera();
      } else if (e.key === "Escape") {
        closeExportMenu();
        closePanels();
      }
    });

    let resizeRaf = 0;
    window.addEventListener("resize", () => {
      if (resizeRaf) return;
      resizeRaf = requestAnimationFrame(() => {
        resizeRaf = 0;
        resizeGL();
        refreshBaseDist(true);
        renderMetricChart();
        updateStageUI(true);
        ["#epsSlider", "#layerSlider"].forEach((sel) => updateRangeFill($(sel)));
      });
    });
  }

  const GIF_ANCHORS = [
    [3, 7, 14], [6, 18, 30], [12, 36, 52], [20, 62, 82], [40, 90, 110],
    [94, 200, 255], [103, 244, 223], [147, 140, 255], [197, 139, 255],
    [255, 143, 168], [255, 210, 128], [255, 255, 255], [240, 248, 252],
  ];

  function exportLayerTitle(pos) {
    if (!state.data) return "";
    const nearest = clamp(Math.round(pos), 0, state.S - 1);
    return layerNameAt(nearest);
  }

  function exportFramePlan() {
    const S = state.S;
    const fps = 20;
    const delay = 50;
    if (S <= 1) return { total: 1, move: 1, hold: 0, fps, delay };
    const layersPerSec = state.speed * Math.max(0.85, (S - 1) / 12);
    const natural = (S - 1) / Math.max(layersPerSec, 1e-3) + 0.55;
    const total = clamp(Math.round(natural * fps), 56, 132);
    const hold = Math.min(10, Math.max(3, Math.round(total * 0.08)));
    const move = Math.max(24, total - hold);
    return { total: move + hold, move, hold, fps, delay };
  }

  function roundRectPath(ctx, x, y, w, h, r) {
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
    ctx.closePath();
  }

  function prepareExportSurface(maxSide) {
    const aspect = window.innerWidth / Math.max(window.innerHeight, 1);
    let EW, EH;
    if (aspect >= 1) {
      EW = maxSide;
      EH = Math.max(2, Math.round(maxSide / aspect));
    } else {
      EH = maxSide;
      EW = Math.max(2, Math.round(maxSide * aspect));
    }
    EW -= EW % 2;
    EH -= EH % 2;
    EW = Math.max(64, EW);
    EH = Math.max(64, EH);
    const out = document.createElement("canvas");
    out.width = EW;
    out.height = EH;
    const ctx = out.getContext("2d", { alpha: false, willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    return { out, ctx, EW, EH };
  }

  function exportBaseCamera() {
    const cam = state.camera;
    return {
      yaw: cam.yaw,
      pitch: -0.10,
      dist: Math.max(cam.baseDist * 1.16, 3.4),
    };
  }

  function captureExportSnapshot() {
    return {
      layerPos: state.layerPos,
      playing: state.playing,
      direction: state.direction,
      hold: state.hold,
      time: state.time,
      tideMix: state.tideMix,
      epsEff: state.epsEff,
      mouseInside: state.mouse.inside,
      forceGeom: state.forceGeom,
      forceBetti: state.forceBetti,
      camera: {
        yaw: state.camera.yaw,
        pitch: state.camera.pitch,
        dist: state.camera.dist,
        targetYaw: state.camera.targetYaw,
        targetPitch: state.camera.targetPitch,
        targetDist: state.camera.targetDist,
      },
    };
  }

  function restoreExportSnapshot(snap) {
    state.exporting = false;
    state.layerPos = snap.layerPos;
    state.playing = snap.playing;
    state.direction = snap.direction;
    state.hold = snap.hold;
    state.time = snap.time;
    state.tideMix = snap.tideMix;
    state.epsEff = snap.epsEff;
    state.mouse.inside = snap.mouseInside;
    state.forceGeom = true;
    state.forceBetti = true;
    state.lastLayerPos = null;
    state.lastEpsEff = null;
    Object.assign(state.camera, snap.camera);
    updatePlayButton();
    updateStageUI(true);
  }

  function applyExportFrame(layerPos, timeSec, baseCam, orbitP) {
    const S = state.S;
    const p = clamp(orbitP, 0, 1);
    state.layerPos = clamp(layerPos, 0, Math.max(0, S - 1));
    state.time = timeSec;
    state.tideMix = state.toggles.tide ? 1 : 0;
    const breath = state.toggles.breath ? 1 + 0.055 * Math.sin(timeSec * 0.82) : 1;
    state.epsEff = clamp(state.epsBase * breath, 0, state.dmax);
    state.coords = interpolateCoords(state.layerPos);
    state.forceGeom = false;
    state.forceBetti = false;
    const cam = state.camera;
    cam.yaw = baseCam.yaw + 0.16 * p;
    cam.targetYaw = cam.yaw;
    cam.pitch = baseCam.pitch;
    cam.targetPitch = baseCam.pitch;
    cam.dist = baseCam.dist;
    cam.targetDist = baseCam.dist;
    updateStageUI(true);
    rebuildGeometry(performance.now());
    return cameraMatrices();
  }

  function drawExportCaption(ctx, EW, EH, layerPos) {
    const cx = EW / 2;
    const eyebrow = stageEyebrow(state.data);
    const title = exportLayerTitle(layerPos);
    const eyebrowPx = clamp(Math.round(EW * 0.0085), 9, 11);
    const titlePx = clamp(Math.round(EW * 0.024), 21, 32);
    const haloRadius = Math.max(EW * 0.34, 220);
    const grad = ctx.createRadialGradient(cx, 38, 0, cx, 38, haloRadius);
    grad.addColorStop(0, "rgba(2,7,13,0.66)");
    grad.addColorStop(0.55, "rgba(2,7,13,0.28)");
    grad.addColorStop(1, "rgba(2,7,13,0)");
    ctx.save();
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, EW, Math.min(EH * 0.34, 150));
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.font = `600 ${eyebrowPx}px "SFMono-Regular","JetBrains Mono",ui-monospace,Menlo,Consolas,monospace`;
    ctx.fillStyle = "rgba(160,222,236,0.70)";
    ctx.fillText(eyebrow.length > 54 ? eyebrow.slice(0, 53) + "…" : eyebrow, cx, 22 + eyebrowPx);
    ctx.font = `italic 400 ${titlePx}px "Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif`;
    ctx.shadowColor = "rgba(0,0,0,0.58)";
    ctx.shadowBlur = 14;
    ctx.fillStyle = "rgba(243,251,253,0.94)";
    const titleY = 22 + eyebrowPx + titlePx * 1.08;
    ctx.fillText(title, cx, titleY);
    ctx.restore();
    return Math.ceil(titleY + 8);
  }

  function drawExportLabels(ctx, cam, EW, EH, captionBottom) {
    if (!state.toggles.labels) return 0;
    const W = window.innerWidth, H = window.innerHeight;
    const sx = EW / W, sy = EH / H;
    const T = state.T;
    const fontPx = clamp(Math.round(EW / 95), 9, 12);
    ctx.save();
    ctx.font = `600 ${fontPx}px "SFMono-Regular","JetBrains Mono",ui-monospace,Menlo,Consolas,monospace`;
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    const padX = Math.max(4, Math.round(fontPx * 0.5));
    const dot = Math.max(3, Math.round(fontPx * 0.34));
    const gap = Math.max(4, Math.round(fontPx * 0.36));
    const h = Math.round(fontPx * 1.6);
    const placed = [{ x: EW * 0.16, y: 0, w: EW * 0.68, h: captionBottom }];
    const items = [];
    for (let i = 0; i < T; i++) {
      const p = tidePointArr(state.coords, i);
      const pr = projectPoint(p[0], p[1], p[2], cam.vp, W, H);
      if (!pr) continue;
      const text = state.data.tokens[i].text;
      const tw = ctx.measureText(text).width;
      const w = Math.ceil(padX * 2 + dot + gap + tw);
      items.push({ i, text, x: pr.x * sx, y: pr.y * sy, w, color: cssRgb(state.tokenColors[i], 1) });
    }
    items.sort((a, b) => a.y - b.y);
    const margin = 5;
    const overlapArea = (r) => {
      let area = 0;
      for (const p of placed) {
        const ox = Math.max(0, Math.min(r.x + r.w, p.x + p.w) - Math.max(r.x, p.x));
        const oy = Math.max(0, Math.min(r.y + r.h, p.y + p.h) - Math.max(r.y, p.y));
        area += ox * oy;
      }
      return area;
    };
    for (const it of items) {
      const lift = Math.max(14, Math.round(fontPx * 1.35));
      const side = Math.max(12, Math.round(fontPx * 1.2));
      const cands = [
        [it.x - it.w / 2, it.y - lift - h],
        [it.x - it.w / 2, it.y + lift],
        [it.x + side, it.y - h / 2],
        [it.x - side - it.w, it.y - h / 2],
        [it.x - it.w / 2 - it.w * 0.5, it.y - lift - h * 0.2],
        [it.x - it.w / 2 + it.w * 0.5, it.y - lift - h * 0.2],
        [it.x - it.w / 2 - it.w * 0.65, it.y + lift * 0.7],
        [it.x - it.w / 2 + it.w * 0.65, it.y + lift * 0.7],
        [it.x - it.w / 2, it.y - lift * 1.8 - h],
        [it.x - it.w / 2, it.y + lift * 1.8],
      ];
      const preferredX = it.x - it.w / 2 + (it.x - EW / 2) * 0.075;
      const preferredY = it.y - lift - h + (it.y - EH * 0.53) * 0.075;
      let best = null;
      let bestScore = Infinity;
      for (const [cx0, cy0] of cands) {
        const r = {
          x: clamp(cx0, margin, Math.max(margin, EW - it.w - margin)),
          y: clamp(cy0, margin, Math.max(margin, EH - h - margin)),
          w: it.w,
          h,
        };
        const score = overlapArea(r) + Math.abs(r.x - preferredX) * 0.02 + Math.abs(r.y - preferredY) * 0.02;
        if (score < bestScore) {
          bestScore = score;
          best = r;
          if (overlapArea(r) === 0) break;
        }
      }
      if (!best) continue;
      placed.push(best);
      const lx = clamp(it.x, best.x + 3, best.x + best.w - 3);
      const ly = clamp(it.y, best.y + 3, best.y + best.h - 3);
      const dist = Math.hypot(it.x - lx, it.y - ly);
      if (dist > fontPx * 1.1) {
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(it.x, it.y);
        ctx.lineTo(lx, ly);
        ctx.strokeStyle = "rgba(172,232,246,0.24)";
        ctx.lineWidth = 0.8;
        ctx.stroke();
        ctx.restore();
      }
      ctx.save();
      ctx.shadowColor = "rgba(0,0,0,0.28)";
      ctx.shadowBlur = 6;
      ctx.shadowOffsetY = 1.5;
      roundRectPath(ctx, best.x, best.y, best.w, h, Math.min(6, h * 0.36));
      ctx.fillStyle = "rgba(3,10,18,0.64)";
      ctx.fill();
      ctx.shadowColor = "transparent";
      ctx.shadowBlur = 0;
      ctx.shadowOffsetY = 0;
      ctx.lineWidth = 1;
      ctx.strokeStyle = "rgba(156,220,240,0.16)";
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(best.x + padX + dot / 2, best.y + h / 2, dot / 2, 0, Math.PI * 2);
      ctx.fillStyle = it.color;
      ctx.fill();
      ctx.fillStyle = "rgba(233,247,250,0.93)";
      ctx.fillText(it.text, best.x + padX + dot + gap, best.y + h / 2 + 0.5);
      ctx.restore();
    }
    ctx.restore();
    return items.length;
  }

  function drawExportCanvas(ctx, EW, EH, layerPos, cam) {
    ctx.drawImage(canvas, 0, 0, EW, EH);
    const captionBottom = drawExportCaption(ctx, EW, EH, layerPos);
    return drawExportLabels(ctx, cam, EW, EH, captionBottom);
  }

  function pickVideoMime() {
    if (typeof MediaRecorder === "undefined" || typeof HTMLCanvasElement.prototype.captureStream !== "function") return null;
    const candidates = [
      "video/webm;codecs=vp9",
      "video/webm;codecs=vp8",
      "video/webm",
      "video/mp4;codecs=avc1.42E01E",
      "video/mp4",
    ];
    for (const mime of candidates) {
      try {
        if (MediaRecorder.isTypeSupported(mime)) return mime;
      } catch (err) {
        void err;
      }
    }
    return null;
  }

  function closeExportMenu() {
    const menu = $("#exportMenu");
    const btn = $("#exportBtn");
    if (menu) menu.hidden = true;
    if (btn) btn.setAttribute("aria-expanded", "false");
  }

  function toggleExportMenu() {
    if (state.exporting || state.loading || state.reprojecting) return;
    const menu = $("#exportMenu");
    const btn = $("#exportBtn");
    if (!menu || !btn) return;
    const open = menu.hidden;
    menu.hidden = !open;
    btn.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      const first = menu.querySelector(".export-option");
      if (first) first.focus({ preventScroll: true });
    }
  }

  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 20000);
  }

  async function exportGif() {
    if (state.exporting || state.loading || state.reprojecting) return false;
    if (!state.data || !state.gl) {
      showToast("Kein Manifold-View vorhanden, der exportiert werden könnte.", "error");
      return false;
    }
    if (typeof GIFLib === "undefined") {
      showToast("GIF-Encoder ist nicht geladen.", "error");
      return false;
    }
    const gl = state.gl;
    state.exporting = true;
    const exportBtn = $("#exportBtn");
    if (exportBtn) exportBtn.disabled = true;
    const snap = captureExportSnapshot();
    state.playing = false;
    state.mouse.inside = false;
    state.hover = -1;
    state.direction = 1;

    const plan = exportFramePlan();
    const { ctx, EW, EH } = prepareExportSurface(960);
    showLoader({
      eyebrow: "MANTA · GIF-Export",
      title: "Der Flug wird gewebt",
      initialMessage: "Baue Farbpalette aus mehreren Schichten …",
      note: `GIF · ${EW}×${EH} · ${plan.total} Frames · 20 fps · 256 Farben · Labels ${state.toggles.labels ? "an" : "aus"}`,
    });
    updateLoaderProgress({ stage: "gif", message: "Baue Farbpalette aus mehreren Schichten …", progress: 0.02 });

    const baseCam = exportBaseCamera();
    const baseTime = state.time;
    let gif = null;
    let palette = null;
    let framesEncoded = 0;
    let bytes = null;
    let error = null;
    try {
      await new Promise((resolve) => requestAnimationFrame(resolve));
      const sampleFrames = 4;
      const perFrameSamples = Math.floor((EW * EH) / 8);
      const samples = new Uint8Array(perFrameSamples * sampleFrames * 4);
      let sampleOffset = 0;
      for (let si = 0; si < sampleFrames; si++) {
        const f = si / (sampleFrames - 1);
        const ep = sstep(0, 1, f);
        const layerPos = (state.S - 1) * ep;
        const timeSec = baseTime + f * (plan.move / plan.fps);
        const cam = applyExportFrame(layerPos, timeSec, baseCam, ep);
        renderFrame(cam);
        gl.finish();
        drawExportCanvas(ctx, EW, EH, layerPos, cam);
        const rgba = ctx.getImageData(0, 0, EW, EH).data;
        for (let pi = 0; pi < EW * EH && sampleOffset < samples.length - 3; pi += 8) {
          const o = pi * 4;
          samples[sampleOffset++] = rgba[o];
          samples[sampleOffset++] = rgba[o + 1];
          samples[sampleOffset++] = rgba[o + 2];
          samples[sampleOffset++] = rgba[o + 3];
        }
        updateLoaderProgress({
          stage: "gif",
          message: `Baue Farbpalette aus Schicht ${si + 1} / ${sampleFrames} …`,
          progress: 0.02 + (0.12 * (si + 1)) / sampleFrames,
        });
        await new Promise((resolve) => requestAnimationFrame(resolve));
      }
      palette = GIFLib.quantize(samples.subarray(0, sampleOffset), 236, { format: "rgb565" });
      for (const c of GIF_ANCHORS) {
        if (palette.length >= 256) break;
        if (!palette.some((p) => p[0] === c[0] && p[1] === c[1] && p[2] === c[2])) palette.push(c.slice());
      }
      gif = GIFLib.GIFEncoder();

      for (let k = 0; k < plan.total; k++) {
        const moveP = Math.min(1, k / Math.max(1, plan.move - 1));
        const ep = sstep(0, 1, moveP);
        const layerPos = (state.S - 1) * ep;
        const timeSec = baseTime + k / plan.fps;
        const cam = applyExportFrame(layerPos, timeSec, baseCam, ep);
        renderFrame(cam);
        gl.finish();
        drawExportCanvas(ctx, EW, EH, layerPos, cam);
        const rgba = ctx.getImageData(0, 0, EW, EH).data;
        const index = GIFLib.applyPalette(rgba, palette, "rgb565");
        if (k === 0) gif.writeFrame(index, EW, EH, { palette, delay: plan.delay, repeat: 0 });
        else gif.writeFrame(index, EW, EH, { delay: plan.delay });
        framesEncoded++;
        if (k % 2 === 0 || k === plan.total - 1) {
          updateLoaderProgress({
            stage: "gif",
            message: `Rendere Frame ${k + 1} / ${plan.total} …`,
            progress: 0.14 + (0.84 * (k + 1)) / plan.total,
          });
          await new Promise((resolve) => setTimeout(resolve, 0));
        }
        await new Promise((resolve) => requestAnimationFrame(resolve));
      }
      gif.finish();
      bytes = gif.bytes();
      updateLoaderProgress({ stage: "gif", message: "GIF wird fertiggestellt …", progress: 0.99 });
      const blob = new Blob([bytes], { type: "image/gif" });
      const modelId = String((state.data.model && state.data.model.id) || "model").replace(/[^a-zA-Z0-9]+/g, "-");
      const filename = `manta_${modelId}_seed${state.data.seed}_${state.data.reduction}.gif`;
      downloadBlob(blob, filename);
      state.lastGifInfo = {
        format: "gif",
        mime: "image/gif",
        filename,
        bytes: bytes.length,
        width: EW,
        height: EH,
        frames: framesEncoded,
        fps: plan.fps,
        labels: state.toggles.labels,
        durationMs: framesEncoded * plan.delay,
      };
      window.__MANTA_LAST_GIF__ = state.lastGifInfo;
      window.__MANTA_LAST_EXPORT__ = state.lastGifInfo;
    } catch (err) {
      error = err;
      console.error(err);
    } finally {
      restoreExportSnapshot(snap);
      if (exportBtn) exportBtn.disabled = false;
      hideLoader();
      if (error) {
        showToast("GIF-Export fehlgeschlagen: " + (error && error.message ? error.message : String(error)), "error", 15000);
      } else if (state.lastGifInfo) {
        const info = state.lastGifInfo;
        showToast(
          `GIF exportiert: ${info.filename} · ${info.width}×${info.height} · ${info.frames} Frames · ${(info.bytes / 1048576).toFixed(1)} MB`,
          "info",
          9000
        );
      }
    }
    return !error;
  }

  async function exportVideo() {
    if (state.exporting || state.loading || state.reprojecting) return false;
    if (!state.data || !state.gl) {
      showToast("Kein Manifold-View vorhanden, der exportiert werden könnte.", "error");
      return false;
    }
    const mime = pickVideoMime();
    if (!mime) {
      showToast("Dieser Browser kann kein Video aufnehmen. Nutze den GIF-Export.", "error", 12000);
      return false;
    }
    const gl = state.gl;
    state.exporting = true;
    const exportBtn = $("#exportBtn");
    if (exportBtn) exportBtn.disabled = true;
    const snap = captureExportSnapshot();
    state.playing = false;
    state.mouse.inside = false;
    state.hover = -1;
    state.direction = 1;

    const { out, ctx, EW, EH } = prepareExportSurface(1280);
    out.style.cssText = "position:fixed;left:-10000px;top:0;pointer-events:none;opacity:0;";
    document.body.appendChild(out);
    showLoader({
      eyebrow: "MANTA · Video-Export",
      title: "Der Flug wird gewebt",
      initialMessage: "Starte Videoaufnahme des Manifolds …",
      note: `Video · ${EW}×${EH} · 30 fps · Truecolor · Labels ${state.toggles.labels ? "an" : "aus"}`,
    });
    updateLoaderProgress({ stage: "video", message: "Starte Videoaufnahme des Manifolds …", progress: 0.02 });

    let recorder = null;
    let stream = null;
    let track = null;
    let error = null;
    let info = null;
    const chunks = [];
    try {
      await new Promise((resolve) => requestAnimationFrame(resolve));
      stream = out.captureStream(30);
      track = stream.getVideoTracks()[0];
      const manualFrames = track && typeof track.requestFrame === "function";
      try {
        recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 9_000_000 });
      } catch (err) {
        void err;
        recorder = new MediaRecorder(stream, { mimeType: mime });
      }
      const stopped = new Promise((resolve, reject) => {
        recorder.onstop = () => resolve();
        recorder.onerror = (ev) => reject((ev && ev.error) || new Error("MediaRecorder-Fehler"));
      });
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size) chunks.push(ev.data);
      };
      recorder.start(250);
      await new Promise((resolve) => requestAnimationFrame(resolve));

      const S = state.S;
      const layersPerSec = state.speed * Math.max(0.85, (S - 1) / 12);
      const natural = S > 1 ? (S - 1) / Math.max(layersPerSec, 1e-3) + 0.6 : 2.2;
      const durationMs = clamp(natural * 1000, 5200, 7200);
      const holdMs = 650;
      const totalMs = durationMs + holdMs;
      const baseCam = exportBaseCamera();
      const baseTime = state.time;
      const t0 = performance.now();
      let framesDrawn = 0;
      let lastUi = 0;
      while (true) {
        const elapsed = performance.now() - t0;
        const p = clamp(elapsed / durationMs, 0, 1);
        const ep = sstep(0, 1, p);
        const layerPos = (S - 1) * ep;
        const timeSec = baseTime + elapsed / 1000;
        const cam = applyExportFrame(layerPos, timeSec, baseCam, ep);
        renderFrame(cam);
        gl.finish();
        drawExportCanvas(ctx, EW, EH, layerPos, cam);
        if (manualFrames) {
          try {
            track.requestFrame();
          } catch (err) {
            void err;
          }
        }
        framesDrawn++;
        if (elapsed - lastUi > 200 || elapsed >= totalMs) {
          lastUi = elapsed;
          updateLoaderProgress({
            stage: "video",
            message: `Nehme Video auf · ${Math.min(elapsed, totalMs) / 1000 >= 1 ? (Math.min(elapsed, totalMs) / 1000).toFixed(1) : "0,0"} s / ${(totalMs / 1000).toFixed(1)} s · Frame ${framesDrawn}`,
            progress: 0.03 + 0.9 * clamp(elapsed / totalMs, 0, 1),
          });
          await new Promise((resolve) => setTimeout(resolve, 0));
        }
        if (elapsed >= totalMs) break;
        await new Promise((resolve) => requestAnimationFrame(resolve));
      }
      updateLoaderProgress({ stage: "video", message: "Video wird finalisiert …", progress: 0.97 });
      recorder.stop();
      await stopped;
      const baseMime = mime.split(";")[0] || "video/webm";
      const blob = new Blob(chunks, { type: baseMime });
      if (!blob.size) throw new Error("Der Browser lieferte keine Videodaten.");
      const ext = baseMime.startsWith("video/mp4") ? "mp4" : "webm";
      const modelId = String((state.data.model && state.data.model.id) || "model").replace(/[^a-zA-Z0-9]+/g, "-");
      const filename = `manta_${modelId}_seed${state.data.seed}_${state.data.reduction}.${ext}`;
      downloadBlob(blob, filename);
      info = {
        format: ext,
        mime: baseMime,
        filename,
        bytes: blob.size,
        width: EW,
        height: EH,
        frames: framesDrawn,
        fps: 30,
        labels: state.toggles.labels,
        durationMs: totalMs,
      };
      state.lastVideoInfo = info;
      window.__MANTA_LAST_VIDEO__ = info;
      window.__MANTA_LAST_EXPORT__ = info;
    } catch (err) {
      error = err;
      console.error(err);
    } finally {
      try {
        if (recorder && recorder.state !== "inactive") recorder.stop();
      } catch (err) {
        void err;
      }
      try {
        if (track) track.stop();
        if (stream) stream.getTracks().forEach((t) => t.stop());
      } catch (err) {
        void err;
      }
      if (out.parentNode) out.parentNode.removeChild(out);
      restoreExportSnapshot(snap);
      if (exportBtn) exportBtn.disabled = false;
      hideLoader();
      if (error) {
        showToast("Video-Export fehlgeschlagen: " + (error && error.message ? error.message : String(error)), "error", 15000);
      } else if (info) {
        showToast(
          `Video exportiert: ${info.filename} · ${info.width}×${info.height} · ${(info.bytes / 1048576).toFixed(1)} MB · ${info.format.toUpperCase()} (Truecolor)`,
          "info",
          9000
        );
      }
    }
    return !error;
  }

  function frame(now) {
    if (state.exporting) {
      requestAnimationFrame(frame);
      return;
    }
    const nowMs = performance.now();
    const dt = Math.min(0.05, Math.max(0, (nowMs - state.lastFrame) / 1000));
    state.lastFrame = nowMs;
    state.time += dt;

    const camS = state.camera;
    if (!reduceMotion && !state.dragging && state.time > state.orbitPauseUntil) {
      camS.targetYaw += dt * 0.05;
    }
    const k = 1 - Math.exp(-dt * 8.5);
    camS.yaw += (camS.targetYaw - camS.yaw) * k;
    camS.pitch += (camS.targetPitch - camS.pitch) * k;
    camS.dist += (camS.targetDist - camS.dist) * k;

    const tideTarget = state.toggles.tide ? 1 : 0;
    state.tideMix += (tideTarget - state.tideMix) * Math.min(1, dt * 3.2);

    const breath = state.toggles.breath ? 1 + 0.055 * Math.sin(state.time * 0.82) : 1;
    state.epsEff = clamp(state.epsBase * breath, 0, state.dmax);

    if (state.data && state.playing && state.S > 1) {
      const layersPerSec = state.speed * Math.max(0.85, (state.S - 1) / 12);
      state.layerPos += layersPerSec * dt;
      if (state.layerPos >= state.S - 1) {
        state.layerPos = state.S - 1;
        state.playing = false;
        state.hold = 0;
        updatePlayButton();
        updateStageUI(true);
      }
    }

    if (state.data) {
      const movedLayer = Math.abs(state.layerPos - (state.lastLayerPos == null ? -999 : state.lastLayerPos)) > 1e-5;
      const movedEps = Math.abs(state.epsEff - (state.lastEpsEff == null ? -999 : state.lastEpsEff)) > 1e-6;
      if (!state.coords || state.forceGeom || movedLayer || movedEps) {
        state.coords = interpolateCoords(state.layerPos);
        state.lastLayerPos = state.layerPos;
        state.lastEpsEff = state.epsEff;
        state.forceGeom = false;
        updateStageUI(false);
        rebuildGeometry(nowMs);
      } else {
        updateStageUI(false);
      }
    }

    const cam = cameraMatrices();
    if (state.data) updateOverlay(cam);
    renderFrame(cam);
    requestAnimationFrame(frame);
  }

  function initApp() {
    try {
      initGL();
    } catch (err) {
      console.error(err);
      showToast("WebGL2 konnte nicht gestartet werden: " + (err && err.message ? err.message : err), "error", 30000);
    }
    setAnalyzeBalance();
    populateStaticUI();
    bindCanvasEvents();
    bindUIEvents();
    refreshBaseDist(false);
    state.camera.targetDist = state.camera.baseDist;
    state.camera.dist = state.camera.baseDist;
    state.lastFrame = performance.now();
    requestAnimationFrame(frame);
    const startModel = BOOT.demoMode ? "synthetic" : ($("#modelSelect").value || BOOT.defaults.model);
    runAnalysis({ model: startModel, preview: false });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initApp);
  } else {
    initApp();
  }
})();

</script>
</body>
</html>
"""


def _render_html(config: dict[str, Any]) -> str:
    boot_json = json.dumps(config, ensure_ascii=False).replace("</", "<\\/")
    return HTML_TEMPLATE.replace("__BOOT_JSON__", boot_json)


class MantaHandler(BaseHTTPRequestHandler):
    demo_mode = False
    numpy_mode = False
    verbose = False

    def log_message(self, fmt: str, *args: Any) -> None:
        if self.verbose:
            sys.stderr.write("[manta] " + fmt % args + "\n")

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status=status)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            config = build_config(self.demo_mode, self.numpy_mode)
            html = _render_html(config).encode("utf-8")
            self._send_bytes(html, "text/html; charset=utf-8")
            return
        if path == "/favicon.ico":
            self._send_bytes(b"", "image/x-icon", status=204)
            return
        if path == "/api/meta":
            self._send_json(build_config(self.demo_mode, self.numpy_mode))
            return
        if path == "/api/health":
            self._send_json({"ok": True, "demoMode": self.demo_mode, "numpyMode": self.numpy_mode})
            return
        if path == "/api/progress":
            query = parse_qs(self.path.split("?", 1)[1]) if "?" in self.path else {}
            client_id = (query.get("clientId") or [None])[0]
            self._send_json(_progress_snapshot(client_id))
            return
        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in ("/api/analyze", "/api/reproject"):
            self._send_json({"error": "Not found"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 2_000_000:
            self._send_json({"error": "Ungültiger Request-Body."}, status=400)
            return
        try:
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("payload must be an object")
        except Exception as exc:
            self._send_json({"error": f"Ungültiges JSON: {exc}"}, status=400)
            return
        try:
            if path == "/api/analyze":
                result = analyze_request(payload, allow_models=not self.demo_mode)
            else:
                result = reproject_request(payload)
            self._send_json(result)
        except UserError as exc:
            self._send_json({"error": str(exc)}, status=422)
        except Exception as exc:
            if self.verbose:
                traceback.print_exc()
            message = f"{type(exc).__name__}: {str(exc)[:600]}"
            hint = ""
            low = message.lower()
            if "connection" in low or "offline" in low or "resolve" in low or "max retries" in low:
                hint = " Prüfe die Internetverbindung für den ersten Modell-Download."
            elif "out of memory" in low or "memory" in low:
                hint = " Wähle ein kleineres Modell (z. B. DistilGPT-2) oder kürze den Prompt."
            elif "gated" in low or "401" in low or "403" in low:
                hint = " Das Modell ist auf Hugging Face nicht öffentlich zugänglich."
            self._send_json({"error": message + hint}, status=500)


class MantaServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _make_server(host: str, port: int) -> MantaServer:
    if port == 0:
        return MantaServer((host, 0), MantaHandler)
    last_error: OSError | None = None
    for candidate in range(port, port + 20):
        try:
            return MantaServer((host, candidate), MantaHandler)
        except OSError as exc:
            last_error = exc
    raise last_error if last_error else OSError("Kein freier Port gefunden")


def _print_banner(url: str, demo_mode: bool, numpy_mode: bool) -> None:
    line = "─" * 64
    print(f"\n  MANTA · Rips manifolds through transformer layers\n  {line}")
    print(f"  Lokal erreichbar:  {url}")
    if demo_mode:
        print("  Modus:             Demo · nur synthetische Kontrollfälle (keine Gewichte)")
    elif numpy_mode:
        print("  Modus:             NumPy-GPT-2-Fallback aktiv (kein PyTorch nötig)")
    else:
        print("  Modus:             echte kleine Transformer · CPU · erster Lauf lädt Gewichte")
    print("  Beenden:           Strg+C")
    print("  Widmung:           Den Mantarochen – aus persönlicher Liebe und Respekt.")
    print(f"  {line}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="manta_manifold.py",
        description="MANTA: Vietoris–Rips manifolds of token embeddings, morphing through transformer layers.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind-Adresse (Standard: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port (Standard: 8765; belegt → nächster freier Port)")
    parser.add_argument("--no-browser", action="store_true", help="Browser nicht automatisch öffnen")
    parser.add_argument("--demo", action="store_true", help="Nur synthetische Kontrollfälle, kein Modell-Download, kein PyTorch nötig")
    parser.add_argument("--verbose", action="store_true", help="Request-Logs und Tracebacks ausgeben")
    parser.add_argument("--no-bootstrap", action="store_true", help="Nicht automatisch per uv neu starten")
    args = parser.parse_args(argv)
    global _LOG_VERBOSE
    _LOG_VERBOSE = bool(args.verbose)

    demo_mode = bool(args.demo or os.environ.get("MANTA_DEMO") == "1")
    numpy_mode = (os.environ.get("MANTA_NUMPY_GPT2") == "1") and not demo_mode
    _log(f"Start · Python {sys.version.split()[0]} · {sys.executable}")
    if demo_mode:
        _log("Modus: Demo · nur synthetische Kontrollfälle, keine Modellgewichte")
    elif numpy_mode:
        _log("Modus: NumPy-GPT-2-Fallback · kein PyTorch nötig · nur GPT-2-Familie")
    else:
        _log(f"Backend: PyTorch {_pkg_version('torch')} · Transformers {_pkg_version('transformers')} · Gerät CPU")
    if not demo_mode:
        _log(f"Hugging-Face-Cache: {_hf_cache_dir()}")
        _log(f"Threads: {os.environ.get('MANTA_THREADS', max(1, min(4, os.cpu_count() or 1)))} · Modelle werden erst beim ersten Lauf geladen")
    if not demo_mode and not numpy_mode:
        has_torch = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None
        if not has_torch:
            if _numpy_fallback_available():
                numpy_mode = True
            else:
                print("MANTA: PyTorch/Transformers fehlen. Nutze `uv run manta_manifold.py` oder `--demo`.", file=sys.stderr)
                return 2

    MantaHandler.demo_mode = demo_mode
    MantaHandler.numpy_mode = numpy_mode
    MantaHandler.verbose = bool(args.verbose)
    try:
        server = _make_server(args.host, args.port)
    except OSError as exc:
        print(f"MANTA: Server konnte nicht starten: {exc}", file=sys.stderr)
        return 1
    actual_port = server.server_address[1]
    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{display_host}:{actual_port}/"
    _print_banner(url, demo_mode, numpy_mode)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n  MANTA: Bis zur nächsten Strömung.\n")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

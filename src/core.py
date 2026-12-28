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


HTML_TEMPLATE = r"""__MANTA_HTML_TEMPLATE__"""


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

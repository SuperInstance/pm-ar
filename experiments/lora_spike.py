"""LoRA-basis feasibility spike: measured costs, no training.

Measures what can be measured without the 9 GB base model: the real
v2f/v2g adapters' ΔW geometry (norms, per-module-type energy,
effective rank, round-to-round cosine), bank synthesis cost, and
storage arithmetic.

Memory discipline (learned by OOM twice): the full ΔW of an E2B
r=32 all-linear adapter is hundreds of millions of parameters.
Everything here streams per-module from a memmap — one ΔW matrix
alive at a time, float32, accumulators only.

Inputs: data/lora/v2{g,f}_adapter_model.safetensors, sha256-verified
against the HF LFS oids (47d0268a... / 35064907...). Config from the
published adapter_config: r=32, alpha=64, all-linear text tower.
"""
from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCALE = 64.0 / 32.0


class AdapterFile:
    """Memmap-backed per-tensor access to one adapter safetensors."""

    def __init__(self, path: Path) -> None:
        self.path = path
        with path.open("rb") as fh:
            (header_len,) = struct.unpack("<Q", fh.read(8))
            self.header = json.loads(fh.read(header_len))
        self.body_offset = 8 + header_len
        self._mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.modules: list[str] = []
        self._a: dict[str, str] = {}
        self._b: dict[str, str] = {}
        for name in self.header:
            if ".lora_A." in name:
                self._a[name.split(".lora_A.")[0]] = name
            elif ".lora_B." in name:
                self._b[name.split(".lora_B.")[0]] = name
        self.modules = sorted(set(self._a) & set(self._b))

    def _tensor(self, name: str) -> np.ndarray:
        meta = self.header[name]
        start, end = meta["data_offsets"]
        raw = self._mm[self.body_offset + start:self.body_offset + end]
        if meta["dtype"] == "BF16":
            u16 = np.frombuffer(raw.tobytes(), dtype=np.uint16)
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        elif meta["dtype"] == "F32":
            arr = np.frombuffer(raw.tobytes(), dtype=np.float32)
        elif meta["dtype"] == "F16":
            arr = np.frombuffer(raw.tobytes(), dtype=np.float16).astype(np.float32)
        else:
            raise ValueError(f"unsupported dtype {meta['dtype']}")
        return arr.reshape(meta["shape"])

    def delta(self, module: str) -> np.ndarray:
        a = self._tensor(self._a[module])
        b = self._tensor(self._b[module])
        return SCALE * (b @ a)


def measure(af: AdapterFile) -> dict:
    norms: dict[str, float] = {}
    by_type: dict[str, float] = {}
    total_sq = 0.0
    dim = 0
    largest, largest_norm = "", 0.0
    for module in af.modules:
        d = af.delta(module)
        n = float(np.linalg.norm(d))
        norms[module] = n
        total_sq += n * n
        dim += d.size
        kind = module.rsplit(".", 1)[-1]
        by_type[kind] = by_type.get(kind, 0.0) + n * n
        if n > largest_norm:
            largest, largest_norm = module, n
        del d
    sv = np.linalg.svd(af.delta(largest), compute_uv=False)
    p = (sv ** 2) / max(float((sv ** 2).sum()), 1e-30)
    eff_rank = float(np.exp(-(p * np.log(np.maximum(p, 1e-30))).sum()))
    mods = af.modules
    thirds = np.array_split(np.arange(len(mods)), 3)
    energy = [float(np.sqrt(sum(norms[mods[i]] ** 2 for i in idx)))
              for idx in thirds]
    return {
        "modules": len(norms), "basis_dim": int(dim),
        "delta_l2": float(np.sqrt(total_sq)),
        "largest_module": largest, "largest_module_l2": largest_norm,
        "largest_module_effective_rank": eff_rank,
        "l2_by_module_type": {k: float(np.sqrt(v))
                              for k, v in sorted(by_type.items())},
        "layer_third_l2": energy,
    }


def streaming_cosine(a: AdapterFile, b: AdapterFile) -> float:
    dot = na = nb = 0.0
    for module in a.modules:
        da = a.delta(module).ravel()
        db = b.delta(module).ravel()
        dot += float(da @ db)
        na += float(da @ da)
        nb += float(db @ db)
        del da, db
    return dot / float(np.sqrt(na * nb))


def synthesis_timing(af: AdapterFile, bases: int = 5, reps: int = 2) -> float:
    """Time Σ w_m ΔW_m streamed per module (5 perturbed copies)."""
    rng = np.random.default_rng(0)
    w = [0.4, 0.25, 0.15, 0.1, 0.1]
    t0 = time.perf_counter()
    for _ in range(reps):
        acc = 0.0
        for module in af.modules:
            d = af.delta(module)
            mixed = d * w[0]
            for i in range(1, bases):
                mixed = mixed + d * (w[i] * rng.normal(1.0, 0.05))
            acc += float(mixed.sum())
            del d, mixed
    return (time.perf_counter() - t0) / reps * 1000


def main() -> int:
    v2g = AdapterFile(ROOT / "data" / "lora" / "v2g_adapter_model.safetensors")
    v2f = AdapterFile(ROOT / "data" / "lora" / "v2f_adapter_model.safetensors")
    results = {
        "adapters": {
            "v2g": "akshayrakheja/neon-brass-gemma4-e2b-sft-v2g-c610",
            "v2f": "akshayrakheja/neon-brass-gemma4-e2b-sft-v2f-c360",
        },
        "config": {"r": 32, "lora_alpha": 64,
                   "targets": "q,k,v,o,gate,up,down (text tower only)",
                   "lineage": "sequential SFT rounds: v2g sits on "
                              "v2f-merged, v2f on v2d-merged"},
        "v2g_stats": measure(v2g),
        "v2f_stats": measure(v2f),
        "cosine_v2f_vs_v2g_delta": streaming_cosine(v2f, v2g),
        "synthesis_ms_cpu_5_bases_streamed": synthesis_timing(v2g),
        "storage": {
            "one_adapter_mb": v2g.path.stat().st_size / 1e6,
            "bank_of_5_mb": 5 * v2g.path.stat().st_size / 1e6,
            "merged_gguf_gb": 3.3,
        },
    }
    out = ROOT / "experiments" / "lora_spike_results.json"
    out.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

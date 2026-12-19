"""PEFT/LoRA basis backend: real adapter weights behind ModelBackend.

The prompt-level bank proved the PM-AR loop; this module wires the
same loop to LoRA bases so the swap is real, not notional:

* :func:`read_safetensors` — a minimal, dependency-free safetensors
  reader (numpy only), enough to materialise adapter tensors on any
  box, including the test VM with no torch installed.
* :func:`lora_delta` — per-module ΔW = (α/r)·B·A from PEFT tensor
  names; :func:`basis_vector_from_adapter` flattens a whole adapter
  into the bank's basis-vector form (sorted module order).
* :class:`PeftBackend` — the serving backend. ``basis_tensor`` works
  from safetensors alone (guard/bank maths needs no GPU); model
  loading, weighted-adapter synthesis (PEFT ``add_weighted_adapter``)
  and generation import torch/peft/transformers lazily, so the test
  suite never requires them.
* :class:`FakePeftBackend` — an in-memory double with the same
  contract, used by tests to prove BasisBank + DivergenceGuard behave
  identically over LoRA-shaped bases.

Serving honesty: ``apply()`` (logit-space addition) is the stub
backend's contract. A real PEFT backend serves through
``synthesise_adapter`` + ``generate``; ``apply`` raises rather than
pretending a flattened ΔW can be added to logits.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

# -- minimal safetensors I/O ---------------------------------------------------

_DTYPES = {
    "F64": (np.float64, 8), "F32": (np.float32, 4), "F16": (np.float16, 2),
    "I64": (np.int64, 8), "I32": (np.int32, 4), "I16": (np.int16, 2),
    "I8": (np.int8, 1), "U8": (np.uint8, 1), "BOOL": (np.bool_, 1),
}


def read_safetensors(path: str | Path) -> dict[str, np.ndarray]:
    """Read a safetensors file into numpy arrays (BF16 widened to F32)."""
    data = Path(path).read_bytes()
    (header_len,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8:8 + header_len])
    body = data[8 + header_len:]
    out: dict[str, np.ndarray] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype = meta["dtype"]
        shape = meta["shape"]
        start, end = meta["data_offsets"]
        raw = body[start:end]
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        elif dtype in _DTYPES:
            np_dtype, _ = _DTYPES[dtype]
            arr = np.frombuffer(raw, dtype=np_dtype).astype(np.float32) \
                if dtype.startswith("F") else np.frombuffer(raw, dtype=np_dtype)
        else:
            raise ValueError(f"unsupported safetensors dtype {dtype!r}")
        out[name] = np.asarray(arr).reshape(shape)
    return out


def write_safetensors(path: str | Path,
                      tensors: dict[str, np.ndarray]) -> None:
    """Write F32 tensors as safetensors (test fixtures, small exports)."""
    header: dict[str, dict] = {}
    body = bytearray()
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        raw = arr.tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape),
                        "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    header_bytes = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(header_bytes))
                           + header_bytes + bytes(body))


# -- LoRA delta extraction -------------------------------------------------------


def lora_delta(tensors: dict[str, np.ndarray], alpha: float,
               r: int) -> dict[str, np.ndarray]:
    """Per-module ΔW = (α/r)·B·A from PEFT adapter tensors.

    PEFT names look like
    ``base_model.model.<module>.lora_A.default.weight``; the module
    key is everything before ``.lora_A`` / ``.lora_B``.
    """
    scale = float(alpha) / float(r)
    a_mats: dict[str, np.ndarray] = {}
    b_mats: dict[str, np.ndarray] = {}
    for name, arr in tensors.items():
        if ".lora_A." in name:
            a_mats[name.split(".lora_A.")[0]] = arr
        elif ".lora_B." in name:
            b_mats[name.split(".lora_B.")[0]] = arr
    out: dict[str, np.ndarray] = {}
    for module in sorted(set(a_mats) & set(b_mats)):
        out[module] = scale * (b_mats[module].astype(np.float64)
                               @ a_mats[module].astype(np.float64))
    return out


def basis_vector_from_adapter(path: str | Path,
                              config: dict) -> np.ndarray:
    """Flatten one adapter file into a bank basis vector."""
    tensors = read_safetensors(path)
    deltas = lora_delta(tensors, alpha=config["lora_alpha"], r=config["r"])
    return np.concatenate([deltas[m].ravel() for m in sorted(deltas)])


def adapter_stats(path: str | Path, config: dict) -> dict:
    """Measured shape of one adapter: modules, ΔW norm, rank spectrum."""
    tensors = read_safetensors(path)
    deltas = lora_delta(tensors, alpha=config["lora_alpha"], r=config["r"])
    norms = {m: float(np.linalg.norm(d)) for m, d in deltas.items()}
    total = float(np.sqrt(sum(n * n for n in norms.values())))
    # Effective rank of the largest module (participation ratio of σ²).
    biggest = max(deltas, key=lambda m: norms[m])
    sv = np.linalg.svd(deltas[biggest], compute_uv=False)
    p = (sv ** 2) / max(float((sv ** 2).sum()), 1e-30)
    eff_rank = float(np.exp(-(p * np.log(np.maximum(p, 1e-30))).sum()))
    by_type: dict[str, float] = {}
    for m, n in norms.items():
        kind = m.rsplit(".", 1)[-1]
        by_type[kind] = by_type.get(kind, 0.0) + n * n
    return {
        "modules": len(deltas),
        "delta_l2": total,
        "largest_module": biggest,
        "largest_module_l2": norms[biggest],
        "largest_module_effective_rank": eff_rank,
        "l2_by_module_type": {k: float(np.sqrt(v))
                              for k, v in sorted(by_type.items())},
        "basis_dim": int(sum(d.size for d in deltas.values())),
    }


# -- backends --------------------------------------------------------------------


class PeftBackend:
    """ModelBackend over real PEFT LoRA adapters on a shared base.

    ``adapters`` is a list of ``(safetensors_path, config_dict)``.
    Basis tensors materialise from safetensors alone; ``load_model``
    brings up torch/peft for synthesis + generation.
    """

    def __init__(self, adapters: Sequence[tuple[str | Path, dict]],
                 base_model_id: Optional[str] = None) -> None:
        self._adapters = [(Path(p), dict(c)) for p, c in adapters]
        self.base_model_id = base_model_id
        self._cache: dict[int, np.ndarray] = {}
        self._model = None
        self._tokenizer = None

    @property
    def num_bases(self) -> int:
        return len(self._adapters)

    def basis_tensor(self, m: int) -> np.ndarray:
        if m not in self._cache:
            path, config = self._adapters[m]
            self._cache[m] = basis_vector_from_adapter(path, config)
        return self._cache[m].copy()

    # -- streamed guard maths (LoRA scale) -------------------------------------
    # A real E2B adapter's ΔW is ~1.8B parameters: dense bank maths
    # (stacking bases into one array) is infeasible, and unnecessary.
    # The divergence guard needs ||ΔW_u − ΔW_prior||, which factorises
    # through the M×M Gram matrix G[i,j] = <ΔW_i, ΔW_j>: precompute G
    # once (streamed per module), then every guard check is O(M²).

    def gram_matrix(self) -> np.ndarray:
        """G[i,j] = <ΔW_i, ΔW_j>, streamed per module, cached."""
        if getattr(self, "_gram", None) is None:
            deltas = [lora_delta(read_safetensors(p), c["lora_alpha"], c["r"])
                      for p, c in self._adapters]
            m = self.num_bases
            gram = np.zeros((m, m))
            modules = sorted(deltas[0])
            for mod in modules:
                vecs = [d[mod].ravel() for d in deltas]
                for i in range(m):
                    for j in range(i, m):
                        gram[i, j] += float(vecs[i] @ vecs[j])
            gram = gram + np.triu(gram, 1).T
            self._gram = gram
        return self._gram

    def mixture_l2(self, weights: Sequence[float],
                   prior_weights: Sequence[float]) -> float:
        """||Σ (w−w0)_m ΔW_m|| via the Gram matrix."""
        d = np.asarray(weights, dtype=float) - np.asarray(prior_weights,
                                                          dtype=float)
        val = float(d @ self.gram_matrix() @ d)
        return float(np.sqrt(max(val, 0.0)))

    def pairwise_cosine(self, i: int, j: int) -> float:
        g = self.gram_matrix()
        denom = float(np.sqrt(g[i, i] * g[j, j]))
        return float(g[i, j] / denom) if denom > 0 else 0.0

    def apply(self, base_logits: np.ndarray, delta: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "PeftBackend serves via synthesise_adapter() + generate(); "
            "logit-space apply() is the stub backend's contract")

    # -- serving (lazy heavy imports) ------------------------------------------

    def load_model(self, device: str = "cuda") -> None:
        """Load base + adapters with PEFT. Requires torch/peft/transformers."""
        import torch  # noqa: F401  (lazy by design)
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.base_model_id is None:
            raise ValueError("base_model_id required to load the model")
        base = AutoModelForCausalLM.from_pretrained(
            self.base_model_id, torch_dtype="auto", device_map=device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.base_model_id)
        model = None
        for i, (path, _cfg) in enumerate(self._adapters):
            adapter_dir = str(path.parent)
            if model is None:
                model = PeftModel.from_pretrained(base, adapter_dir,
                                                  adapter_name=f"basis-{i}")
            else:
                model.load_adapter(adapter_dir, adapter_name=f"basis-{i}")
        self._model = model

    def synthesise_adapter(self, weights: Sequence[float],
                           name: str = "pmar-mixture") -> str:
        """Weighted adapter synthesis: ΔW = Σ w_m ΔW_m via PEFT."""
        if self._model is None:
            raise RuntimeError("call load_model() first")
        names = [f"basis-{i}" for i in range(self.num_bases)]
        self._model.add_weighted_adapter(
            names, [float(w) for w in weights], name,
            combination_type="linear")
        self._model.set_adapter(name)
        return name

    def generate(self, prompt: str, max_new_tokens: int = 256) -> str:
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("call load_model() first")
        inputs = self._tokenizer(prompt, return_tensors="pt").to(
            self._model.device)
        out = self._model.generate(**inputs, max_new_tokens=max_new_tokens)
        return self._tokenizer.decode(out[0], skip_special_tokens=True)


class FakePeftBackend:
    """In-memory PEFT double: same contract, no files, no torch.

    Each basis is a list of ``(A, B)`` matrix pairs (one per module);
    ``basis_tensor`` returns the flattened (α/r)·B·A concatenation,
    exactly as :class:`PeftBackend` computes from safetensors.
    """

    def __init__(self, bases: Sequence[Sequence[tuple[np.ndarray, np.ndarray]]],
                 alpha: float = 64.0, r: int = 32) -> None:
        self._bases = bases
        self._scale = alpha / r
        self.synthesised: list[tuple[list[float], str]] = []

    @property
    def num_bases(self) -> int:
        return len(self._bases)

    def basis_tensor(self, m: int) -> np.ndarray:
        parts = [self._scale * (B @ A) for A, B in self._bases[m]]
        return np.concatenate([p.ravel() for p in parts])

    def apply(self, base_logits: np.ndarray, delta: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "FakePeftBackend mirrors PeftBackend: serve via "
            "synthesise_adapter() + generate()")

    def synthesise_adapter(self, weights: Sequence[float],
                           name: str = "pmar-mixture") -> str:
        self.synthesised.append(([float(w) for w in weights], name))
        return name

    def gram_matrix(self) -> np.ndarray:
        vecs = [self.basis_tensor(i) for i in range(self.num_bases)]
        return np.array([[float(a @ b) for b in vecs] for a in vecs])

    def mixture_l2(self, weights: Sequence[float],
                   prior_weights: Sequence[float]) -> float:
        d = np.asarray(weights, dtype=float) - np.asarray(prior_weights,
                                                          dtype=float)
        return float(np.sqrt(max(float(d @ self.gram_matrix() @ d), 0.0)))

    def pairwise_cosine(self, i: int, j: int) -> float:
        g = self.gram_matrix()
        denom = float(np.sqrt(g[i, i] * g[j, j]))
        return float(g[i, j] / denom) if denom > 0 else 0.0

    def generate(self, prompt: str, max_new_tokens: int = 256) -> str:
        return f"[fake-peft reply to {prompt[:24]!r}]"

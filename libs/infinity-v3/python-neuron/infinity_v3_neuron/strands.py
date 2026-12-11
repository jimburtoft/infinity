"""Strands Decider on Trainium2: one Infinity replica = one tensor-parallel copy of the
strands-decider Neuron backend (`strands_decider.backends.neuron`, from PR #189, pinned).

Infinity's router renders the strands-chat prompts (`--decision-protocol strands`), batches
each request's questions atomically and computes the answers. This executor gets flat block
decisions (`layout == "flat"`: packed ids, offsets, `prefix_lengths`, readout rows 0..k),
groups each request's rows by their shared state, runs the backend's `forward(state,
questions)` for the final-norm hidden states, and applies the checkpoint readout
`z = bf16(W bf16(h))` (strands_decider.core.readout_logits). Rows: `[z_0 .. z_{k-1}, pad, 1.0]`.

    infinity_v3 --model-id /models/sd26b --decision-protocol strands --backend python-backend \
        --python-config '{"backend":"neuron","executor":"strands","cores_per_copy":4,"lnc":2}'

Config keys:
    executor         "strands" (required; the default executor is Laya)
    cores_per_copy   logical NeuronCores per copy = the copy's tensor-parallel degree (default 4)
    copies           number of copies (default: all visible cores / cores_per_copy)
    core_offset      first logical core (default 0)
    lnc              logical NeuronCore size (default 2)
    python           interpreter the backend's rank workers run (default <sys.prefix>/bin/python3)
    port_base        torch.distributed port of copy 0 (default 29600; copy i uses port_base + i)
    comm_base        collectives root port of copy 0 (default 62182; copy i uses comm_base + 10 * i)
    warm             STRANDS_NEURON_WARM: "default", "none" or "state:question tokens:questions,..."
    warm_bodies      a jsonl of /v1/systemone request bodies: at startup every copy runs one pass of each
                     distinct pass shape they reach (rendered with strands_decider.core), so no replica
                     loads or compiles a graph inside the 60 s inference deadline
    warm_questions   also warm each warm_bodies request with its first question repeated N times, for
                     each N listed (default [1])
    env              extra environment for every copy (STRANDS_NEURON_* tuning, e.g. MOE_ROUTED)
    cpusets          "numa" (default on multi-device hosts): pin each copy (its child and rank workers) to an
                     equal share of the vCPUs of the NUMA node its NeuronCores attach to (neuron-ls); "none";
                     or a list of explicit "a-b,c" sets, one per copy

Each copy's host BLAS pool is limited to one thread: the readout is the only host BLAS work, and
a default pool per copy (one thread per vCPU) spins on every request and takes the other copies'
vCPUs.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import numpy as np

_COPY_ENV = "INFINITY_NEURON_STRANDS_COPY"
_TIMING = os.environ.get("INFINITY_NEURON_TIMING", "0") == "1"
# Every host thread pool a copy could start: the copies share the instance's vCPUs.
_ONE_THREAD = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}


def _same_images(a: list | None, b: list | None) -> bool:
    """Two rows' images are the same (same placeholders and patches): their state is one pass."""
    if not a or not b:
        return not a and not b
    return len(a) == len(b) and all(
        x[:3] == y[:3] and (x[3] is y[3] or np.array_equal(x[3], y[3])) for x, y in zip(a, b))


def is_strands(config: dict) -> bool:
    return config.get("executor") == "strands"


def _visible(config: dict, lnc: int) -> int:
    from . import _visible_cores

    return _visible_cores({**{k: v for k, v in config.items() if k == "cores"}, "lnc": lnc})


def process_groups(config: dict) -> list[dict]:
    """One child per copy. Cores are not pinned in the child: the backend's rank workers each
    take one core of the copy's range (STRANDS_NEURON_CORES), and nothing in the child or the
    router initialises the Neuron runtime."""
    lnc = int(config.get("lnc", 2))
    per = int(config.get("cores_per_copy", 4))
    offset = int(config.get("core_offset", 0))
    if per < 1 or per & (per - 1):
        raise ValueError("cores_per_copy must be a power of two, not %d" % per)
    if offset % per:
        raise ValueError("core_offset %d must be a multiple of cores_per_copy %d" % (offset, per))
    copies = int(config.get("copies") or (_visible(config, lnc) - offset) // per)
    if copies < 1:
        raise ValueError("no room for a %d-core copy" % per)
    port_base, comm_base = int(config.get("port_base", 29600)), int(config.get("comm_base", 62182))
    extra = {str(k): str(v) for k, v in (config.get("env") or {}).items()}
    pin = config.get("cpusets", "numa")
    sets = (_numa_cpusets(per, copies, offset, lnc) if pin == "numa" else
            list(pin) if isinstance(pin, list) else [])
    groups = []
    for i in range(copies):
        lo = offset + i * per
        env = {
            **_ONE_THREAD,
            "STRANDS_NEURON_TP": str(per),
            "STRANDS_NEURON_CORES": "%d-%d" % (lo, lo + per - 1),
            "STRANDS_NEURON_PORT": str(port_base + i),
            "STRANDS_NEURON_HOST_BLAS_THREADS": "1",
            "NEURON_RT_ROOT_COMM_ID": "127.0.0.1:%d" % (comm_base + 10 * i),
            "NEURON_LOGICAL_NC_CONFIG": str(lnc),
            _COPY_ENV: str(i),
            **({"INFINITY_NEURON_STRANDS_CPUS": sets[i]} if i < len(sets) and sets[i] else {}),
            **extra,
        }
        groups.append({"env": env, "devices": [0]})
    return groups


def capabilities(config: dict) -> dict:
    if os.environ.get(_COPY_ENV) is not None:
        return {"visible_device_count": 1, "supports_replication": False}
    return {"visible_device_count": len(process_groups(config)), "supports_replication": True}


def _numa_cpusets(per: int, copies: int, offset: int, lnc: int) -> list[str]:
    """tools/neuron/cpusets.py's split: each copy gets an equal share of its NUMA node's vCPUs."""
    import re
    import subprocess

    try:
        out = subprocess.run(["neuron-ls"], capture_output=True, text=True, timeout=30).stdout
    except Exception:  # noqa: BLE001
        return []
    core_cpus: dict[int, tuple[int, ...]] = {}
    for line in out.splitlines():
        m = re.match(r"\|\s*\d+\s*\|\s*\d+\s*\|\s*(\d+)-(\d+)\s*\|.*?\|\s*([\d,\-]+)\s*\|\s*\d+\s*\|", line)
        if not m:
            continue
        cpus: list[int] = []
        for part in m.group(3).split(","):
            a, b = map(int, part.split("-"))
            cpus += range(a, b + 1)
        lo, hi = int(m.group(1)), int(m.group(2))
        # neuron-ls lists logical cores at the host default LNC (2 on trn2); convert to `lnc`
        scale = 2 // lnc if lnc in (1, 2) else 1
        for c in range(lo * scale, (hi + 1) * scale):
            core_cpus[c] = tuple(cpus)
    if not core_cpus:
        return []
    groups: dict[tuple[int, ...], list[int]] = {}
    for i in range(copies):
        groups.setdefault(core_cpus.get(offset + i * per, ()), []).append(i)
    sets = [""] * copies
    for cpus, members in groups.items():
        share = len(cpus) // len(members)
        for j, i in enumerate(members):
            sets[i] = ",".join(map(str, cpus[j * share:(j + 1) * share]))
    return sets


def _parse_cpus(spec: str) -> set[int]:
    out: set[int] = set()
    for part in spec.split(","):
        if part:
            a, _, b = part.partition("-")
            out.update(range(int(a), int(b or a) + 1))
    return out


def _limit_blas() -> None:
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return
    threadpool_limits(limits=1, user_api="blas")


class StrandsExecutor:
    def __init__(self, model_path: str, config: dict, serving_limits: dict | None, model_type: str):
        if model_type != "decision":
            raise ValueError("the strands executor serves decision checkpoints; got %r" % model_type)
        import multiprocessing

        # This child is a copy of the Rust router with Python embedded: sys.executable is not a
        # Python interpreter, so the backend's spawned rank workers need one named.
        if os.environ.get("INFINITY_NEURON_STRANDS_CPUS"):
            # The rank workers spawned below inherit the affinity.
            os.sched_setaffinity(0, _parse_cpus(os.environ["INFINITY_NEURON_STRANDS_CPUS"]))
        python = config.get("python") or os.path.join(sys.prefix, "bin", "python3")
        multiprocessing.set_executable(python)
        os.environ.setdefault("STRANDS_NEURON_WARM", str(config.get("warm", "default")))
        _limit_blas()
        from strands_decider.backends.neuron import load_backend
        from strands_decider.core import load_readout
        from strands_decider.core.readout import round_to_bf16

        limit = int((serving_limits or {}).get("max_input_length") or 32768)
        started = time.time()
        self.backend = load_backend(model_path, max_length=min(limit, 32768))
        # Hidden states out; the readout runs here (the core's arithmetic, below).
        self.backend.applies_readout = False
        self._w64 = round_to_bf16(load_readout(model_path)).astype(np.float64).T.copy()
        if config.get("warm_bodies"):
            self.backend.warm_s.update(self._warm_bodies(model_path, config, limit))
        self.closed = False
        self.copy = os.environ.get(_COPY_ENV, "0")
        self._t = {"batches": 0, "groups": 0, "rows": 0, "forward_s": 0.0, "host_s": 0.0}
        print("strands copy %s ready in %.0f s (tp %d, cores %s, warm %s)" % (
            self.copy, time.time() - started, self.backend.tp, os.environ.get("STRANDS_NEURON_CORES"),
            {k: round(v, 1) for k, v in self.backend.warm_s.items()}), file=sys.stderr, flush=True)

    def _warm_bodies(self, model_path: str, config: dict, limit: int) -> dict:
        """One forward (all its passes) per distinct rendered shape of the warm_bodies requests."""
        from strands_decider.core import Request, load_tokenizer, render

        tok = load_tokenizer(model_path)
        b, seen, out = self.backend, set(), {}
        for line in open(config["warm_bodies"], encoding="utf-8"):
            if not line.strip():
                continue
            body = json.loads(line)
            for n in config.get("warm_questions", [1]):
                q = dict(body)
                if n > 1:
                    first = next(iter(body["questions"].values()))
                    q["questions"] = {"q%03d" % i: first for i in range(n)}
                try:
                    r = render(Request.model_validate(q), tok, max_length=limit)
                except ValueError:
                    continue
                state = list(r.state_ids)
                qs = [list(x.question_ids) for x in r.questions.values()]
                # Every pass of the request (forward splits long requests into several), keyed by
                # the lengths that decide their buckets.
                key = (len(state), tuple(len(x) for x in qs))
                if key in seen:
                    continue
                seen.add(key)
                t = time.time()
                b.forward(state, qs)
                out["%d/%d/%d" % (len(state), sum(len(x) for x in qs), len(qs))] = time.time() - t
        return out

    def _readout(self, hidden: np.ndarray) -> np.ndarray:
        """strands_decider.core.readout_logits with the weight pre-rounded: z = bf16(W bf16(h))."""
        from strands_decider.core.readout import round_to_bf16

        h = round_to_bf16(hidden).astype(np.float64)
        return round_to_bf16((h @ self._w64).astype(np.float32))

    def _decide(self, payload: dict) -> np.ndarray:
        n = int(payload["batch_size"])
        offs = np.asarray(payload["marker_offsets"]).reshape(-1)
        counts = [int(offs[i + 1] - offs[i]) for i in range(n)]
        width = max(counts + [0]) + 1
        out = np.zeros((n, width), dtype=np.float32)
        out[:, width - 1] = 1.0
        if payload.get("layout") != "flat":
            # Startup and health probes (Warmup rows): no options, nothing to run.
            if any(counts):
                raise ValueError("the strands executor takes block decisions (layout 'flat')")
            return out
        # Images: (sequence, first placeholder, image) triples, each image's patch grid and its
        # HWC 16 x 16 x 3 patches in [0, 1] (Infinity's Gemma 4 processor).
        refs = np.asarray(payload["image_refs"]).reshape(-1, 3)
        by_row: dict[int, list] = {}
        if len(refs):
            from strands_decider.core import NO_VISION

            if not getattr(self.backend, "takes_images", False):
                raise ValueError(NO_VISION)
            grids = np.asarray(payload["image_grids"]).reshape(-1, 2)
            poffs = np.asarray(payload["image_pixel_offsets"]).reshape(-1)
            pix = np.asarray(payload["image_pixels"])
            for seq, start, img in refs.tolist():
                r, c = (int(v) for v in grids[img])
                patches = pix[poffs[img]:poffs[img + 1]].reshape(r * c, -1)
                by_row.setdefault(int(seq), []).append((int(start), r, c, patches))
        ids = np.asarray(payload["input_ids"]).reshape(-1)
        cu = np.asarray(payload["cumulative_seq_lengths"]).reshape(-1)
        prefix = np.asarray(payload["prefix_lengths"]).reshape(-1)
        # Consecutive rows with the same state are one request's questions (decide_group keeps
        # them together); each group is one backend call.
        groups: list[tuple[list[int], list[int]]] = []
        for i in range(n):
            if not counts[i]:
                continue
            p = int(prefix[i])
            row = ids[cu[i]:cu[i + 1]]
            if p <= 0 or p >= len(row):
                raise ValueError("row %d: prefix %d of %d tokens" % (i, p, len(row)))
            state = row[:p]
            if groups and len(groups[-1][0]) == p and np.array_equal(
                    ids[cu[groups[-1][1][0]]:cu[groups[-1][1][0]] + p], state) and (
                    _same_images(by_row.get(groups[-1][1][0]), by_row.get(i))):
                groups[-1][1].append(i)
            else:
                groups.append((state.tolist(), [i]))
        t_fwd = 0.0
        t0 = time.perf_counter()
        for state, rows in groups:
            questions = [ids[cu[i] + int(prefix[i]):cu[i + 1]].tolist() for i in rows]
            t = time.perf_counter()
            imgs = by_row.get(rows[0])
            hidden = (self.backend.forward_patches(state, questions, imgs) if imgs
                      else self.backend.forward(state, questions))
            t_fwd += time.perf_counter() - t
            z = self._readout(np.asarray(hidden, dtype=np.float32))
            for j, i in enumerate(rows):
                out[i, :counts[i]] = z[j, :counts[i]]
        if _TIMING:
            self._t["batches"] += 1
            self._t["groups"] += len(groups)
            self._t["rows"] += n
            self._t["forward_s"] += t_fwd
            self._t["host_s"] += time.perf_counter() - t0 - t_fwd
            if self._t["batches"] % 100 == 0:
                print("NEURON_TIMING copy %s %s" % (self.copy, json.dumps(
                    {k: round(v, 3) for k, v in self._t.items()})), file=sys.stderr, flush=True)
        return out

    def submit(self, route: str, response: Any, payload: dict) -> None:
        if self.closed:
            response.set_exception(RuntimeError("executor is closed"))
            return
        try:
            if route != "decide":
                raise ValueError("the strands executor serves route 'decide' only; got %r" % route)
            result = self._decide(payload)
        except BaseException as error:  # noqa: BLE001 - delivered to the Rust side
            response.set_exception(error)
        else:
            response.set_result(result)

    def healthy(self) -> bool:
        return not self.closed

    def close(self) -> None:
        """Stops the ranks within Infinity's shutdown grace: stop to all, then a bounded join."""
        if self.closed:
            return
        self.closed = True
        b = self.backend
        b._closed = True  # noqa: SLF001 - the backend's own close joins ranks one by one, 30 s each
        try:
            b._send(("stop",))  # noqa: SLF001
        except (OSError, ValueError):
            pass
        deadline = time.time() + 10
        for p in b._procs:  # noqa: SLF001
            p.join(timeout=max(0.1, deadline - time.time()))
        for p in b._procs:  # noqa: SLF001
            if p.is_alive():
                p.terminate()

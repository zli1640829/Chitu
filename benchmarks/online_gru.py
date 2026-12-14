"""Single-GPU Qwen2.5-0.5B scheduling probe. All inference stays on CPU."""

from collections import deque
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from build_gru_sequences import FEATURES
from stall_features import CHUNK, KV_BYTES_PER_TOKEN, PROJECTION_WEIGHTS


class OnlineGRU:
    def __init__(self, name):
        if name not in ("tf0", "tf50"):
            raise ValueError(name)
        self.name = name
        path = Path(__file__).with_name("gru_models") / f"{name.upper()}.pt"
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if (
            ck["features"] != FEATURES
            or ck["tf_percent"] != int(name[2:])
            or ck["seed"] != 290
            or ck["transform"] != "signed_log1p"
        ):
            raise ValueError(f"Unexpected GRU checkpoint metadata in {path}")
        self.center = ck["center"].numpy()
        self.scale = ck["scale"].numpy()
        w = {k: v.numpy() for k, v in ck["state_dict"].items()}
        self.wx, self.wh = w["body.weight_ih_l0"], w["body.weight_hh_l0"]
        self.bx, self.bh = w["body.bias_ih_l0"], w["body.bias_hh_l0"]
        self.head, self.bias = w["head.weight"], w["head.bias"]
        self.hidden = np.zeros(self.wh.shape[1], dtype=np.float32)
        self.step(self.center)
        self.reset()

    def reset(self):
        self.hidden.fill(0)
        self.context = {}
        self.times = deque(maxlen=8)
        self.last_decode = self.streak = self.prev_queue = self.prev_action = 0
        self.prev_ms = 0.0
        self.pending = self.report = None

    def step(self, features):
        # PyTorch GRU gate order is reset, update, candidate. Small CPU
        # matrix-vector products avoid framework dispatch and device transfers.
        x = np.asarray(features, dtype=np.float32)
        x = (np.sign(x) * np.log1p(np.abs(x)) - self.center) / self.scale
        a = self.wx @ x + self.bx
        b = self.wh @ self.hidden + self.bh
        n = self.hidden.size
        gates = 1 / (1 + np.exp(-(a[: 2 * n] + b[: 2 * n])))
        candidate = np.tanh(a[2 * n :] + gates[:n] * b[2 * n :])
        h = candidate + gates[n:] * (self.hidden - candidate)
        return h, self.head @ h + self.bias

    def before(self, pool, ts, ready, queue, tokens):
        if self.context and not any(k in pool for k in self.context):
            self.reset()
        self.ts, self.ready, self.queue, self.tokens = ts, ready, queue, tokens
        self.pending = self.report = None

    def prefer_decode(self):
        start = perf_counter_ns()
        q = self.queue
        # The training sequences begin after the cohort has started decoding.
        if not self.times or not q or not self.ready:
            return False
        features = [
            len(self.ready),
            q,
            self.tokens,
            self.tokens / q,
            self.streak,
            (self.ts - self.last_decode) / 1e6,
            sum(self.times) / len(self.times),
            self.prev_ms,
            q - self.prev_queue,
            sum(self.context[k] for k in self.ready) * KV_BYTES_PER_TOKEN / 2**20,
            2 * PROJECTION_WEIGHTS * min(self.tokens, CHUNK) / 1e9,
            self.prev_action,
        ]
        self.pending, logits = self.step(features)
        decode = bool(logits[1] >= logits[0])
        self.report = dict(
            decode=decode,
            margin=float(logits[1] - logits[0]),
            us=(perf_counter_ns() - start) / 1000,
        )
        return decode

    def after(self, call, elapsed):
        # Commit the recurrent state only for a nonempty batch. History
        # follows the executed type, including resource-driven fallbacks.
        if self.pending is not None:
            self.hidden = self.pending
        decode = call["types"][0] == "Decode"
        if decode:
            self.last_decode = self.ts
            self.times.append(elapsed)
            for k in call["selected"]:
                self.context[k] += 1
        self.streak = self.streak + 1 if not decode and self.ready else 0
        self.prev_action = int(decode)
        self.prev_queue = self.queue
        self.prev_ms = elapsed

"""CPU-only contention features for the single-GPU Qwen2.5-0.5B sweep."""

from collections import deque

# Transformer projections per layer: Q, K, V, O and three gated MLP matrices.
HIDDEN, KV_WIDTH, FFN, LAYERS = 896, 2 * 64, 4864, 24
PROJECTION_WEIGHTS = LAYERS * (2 * HIDDEN * (HIDDEN + KV_WIDTH) + 3 * HIDDEN * FFN)
KV_BYTES_PER_TOKEN = 2 * LAYERS * KV_WIDTH * 2  # K and V, 16-bit elements
CHUNK = 2048
WINDOW = 8


class StallMonitor:
    """Emit once per initial cohort, just before the step after first contention.

    This estimates work for a homogeneous, synchronized, non-speculative
    cohort. It does not measure GPU time, DRAM traffic or achieved FLOP/s.
    """

    def __init__(self):
        self.decode_times = deque(maxlen=WINDOW)
        self.context = 0
        self.pending = None
        self.emitted = False
        self.width = 0

    def before(self, ts, ready, queued, tokens):
        if self.pending is None:
            return None
        start, count, prompt_tokens = self.pending
        self.pending = None
        self.emitted = True
        if ready != self.width or len(self.decode_times) < WINDOW:
            return None
        cadence = (start - self.decode_times[0]) / WINDOW
        if cadence <= 0 or ts <= start:
            return None
        elapsed = ts - start
        # Upper bound on tokens in a full first prefill chunk. A partial
        # prompt still counts at full length in the ready queue snapshot.
        cap = min(prompt_tokens, CHUNK)
        kv_bytes = self.context * KV_BYTES_PER_TOKEN
        return dict(
            ready_decode=ready,
            first_queue=count,
            first_mean_prompt_tokens=prompt_tokens / count,
            next_queue=queued,
            next_full_prompt_tokens=tokens,
            decode_cadence_ms=cadence / 1e6,
            first_prefill_interval_ms=elapsed / 1e6,
            prefill_to_decode_ratio=elapsed / cadence,
            since_decode_ms=(ts - self.decode_times[-1]) / 1e6,
            decode_kv_read_mib_est=kv_bytes / 2**20,
            prefill_projection_gflops_cap=2 * PROJECTION_WEIGHTS * cap / 1e9,
            decode_projection_flop_per_byte_est=(
                2 * PROJECTION_WEIGHTS * ready / (2 * PROJECTION_WEIGHTS + kv_bytes)
            ),
        )

    def after(self, ts, ready, queued, tokens, kind, selected):
        if kind == "Prefill" and not ready:
            self.decode_times.clear()
            self.context = tokens
            self.width = selected
            self.emitted = queued != selected or tokens > CHUNK
            self.pending = None
        elif not self.emitted:
            if kind == "Decode" and selected == self.width:
                self.decode_times.append(ts)
                self.context += selected
            elif kind == "Prefill" and ready == self.width and queued:
                self.pending = (ts, queued, tokens)
            elif selected:
                self.emitted = True

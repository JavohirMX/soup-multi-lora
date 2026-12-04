import os


def _f(name, default):
    return type(default)(os.environ.get(name, default))


MODEL_ID = os.environ.get("SOUP_MODEL", "Qwen/Qwen3-0.6B")
HOST = os.environ.get("SOUP_HOST", "127.0.0.1")
PORT = _f("SOUP_PORT", 8000)
ADAPTER_DIR = os.environ.get("SOUP_ADAPTER_DIR", "/tmp/soup-adapters")

# engine
MB_TOKENS = _f("SOUP_MB_TOKENS", 4096)        # real tokens per forward/backward
MB_PAD = _f("SOUP_MB_PAD", 8192)              # rows x longest row per micro-batch (attention padding)
ITER_TOKENS = _f("SOUP_ITER_TOKENS", 4096)    # tokens of one iteration; matches MB_TOKENS to avoid tiny tail MBs
BATCH_FILL = _f("SOUP_BATCH_FILL", 0)         # batch tokens allowed into an iteration that already has a fast job
FAST_FILL_TO = _f("SOUP_FAST_FILL_TO", 0)     # top up tiny fast steps with batch steps only up to this total token cap
BATCH_GAP = _f("SOUP_BATCH_GAP", 0)           # tokens of one batch iteration after a fast step has already returned
BATCH_SLACK = 45.0                            # skip that batch step when any fast job has this little time left
LRSF_SLACK = _f("SOUP_LRSF_SLACK", 120.0)     # use most-remaining-steps batch order above this deadline slack
DISPATCH_CAP = _f("SOUP_DISPATCH_CAP", 6144)  # max queued+running batch tokens per worker from central pull queue
CE_CHUNK = _f("SOUP_CE_CHUNK", 1024)          # answer tokens per lm_head chunk (Triton CE optimal)
GRAD_CKPT = _f("SOUP_GRAD_CKPT", 0)
LEN_JITTER = float(os.environ.get("SOUP_LEN_JITTER", "-1.0"))  # <0: random step order; >=0: length-grouped + jitter
ADAPTER_MEM_GB = _f("SOUP_ADAPTER_MEM_GB", 6.0)  # resident adapter weights + grads + Adam states per GPU
N_WORKERS = _f("SOUP_WORKERS", 0)             # 0: one per visible GPU
ELASTIC_SPLIT = _f("SOUP_ELASTIC_SPLIT", 1)   # 1: split lone/fast steps across idle peer GPU
SPLIT_MIN_TOKENS = _f("SOUP_SPLIT_MIN_TOKENS", 1536)
PREEMPT_EVICT = _f("SOUP_PREEMPT_EVICT", 1)   # 1: immediately migrate/requeue batch jobs paused behind fast arrivals
STEAL_COOLDOWN_S = float(os.environ.get("SOUP_STEAL_COOLDOWN", "0.25"))
REQUEUE_UNSTARTED = _f("SOUP_REQUEUE_UNSTARTED", 0)
MULTI_STEAL = _f("SOUP_MULTI_STEAL", 0)
STRANDED_SPLIT = _f("SOUP_STRANDED_SPLIT", 0)

BATCH_WINDOW = 360.0
FAST_MIN = 60.0


def engine_kwargs():
    return {"mb_tokens": MB_TOKENS, "mb_pad": MB_PAD, "ce_chunk": CE_CHUNK, "grad_ckpt": bool(GRAD_CKPT)}

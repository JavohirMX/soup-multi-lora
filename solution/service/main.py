"""Entry point: start the HTTP server at once, load the base on every GPU in the background; /v1/stats returns 200
only when every worker has loaded the model and warmed up its kernels."""
import os
import threading

import uvicorn

from . import config as C
from .api import Service, create_app


def model_path():
    pinned = os.environ.get("SOUP_MODEL_PATH", "")
    if pinned and os.path.isdir(pinned):
        return pinned
    if os.path.isdir(C.MODEL_ID):
        return C.MODEL_ID
    from huggingface_hub import snapshot_download
    return snapshot_download(C.MODEL_ID, local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1")


def devices():
    import torch
    n = torch.cuda.device_count()
    if n:
        k = C.N_WORKERS or n
        return [f"cuda:{i % n}" for i in range(k)]
    return ["cpu"] * (C.N_WORKERS or 1)


def main():
    sc = os.environ.get("SOUP_SINGLE_COMPILE", "0")
    print(f"SCHED mb={C.MB_TOKENS} iter={C.ITER_TOKENS} ce={C.CE_CHUNK} "
          f"batch_fill={C.BATCH_FILL} fast_fill_to={C.FAST_FILL_TO} batch_gap={C.BATCH_GAP} "
          f"single_compile={sc}", flush=True)
    holder = {}
    app = create_app(holder)

    def boot():
        holder["svc"] = Service(model_path(), devices())

    if __import__("multiprocessing").current_process().name == "MainProcess":
        threading.Thread(target=boot, daemon=True).start()
    uvicorn.run(app, host=C.HOST, port=C.PORT, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()

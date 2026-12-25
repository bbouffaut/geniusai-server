import io
import os
import time
import signal
from config import (
    CLIP_IMAGE_SIZE,
    CLIP_MODEL_CACHE_PATH,
    CLIP_MODEL_ID,
    EMBEDDING_MODEL_KEY,
    FETCH_MODELS,
    MODEL_CACHE_PATH,
    OK_FILE_PATH,
    PID_FILE_PATH,
    TEXT_EMBEDDING_MAX_LENGTH,
    TEXT_EMBEDDING_MODEL_ID,
    TEXT_EMBEDDING_POOLING,
    TEXT_EMBEDDING_QUERY_INSTRUCTION,
    TORCH_DEVICE,
    logger,
)
import threading
import datetime
import gc
import torch
import torch.nn.functional as F
import tqdm
from transformers import AutoModel, AutoTokenizer
from huggingface_hub import snapshot_download, HfApi


# Lazy-loadable global model instances
# model and tokenizer start as None and will be loaded on first use.
model = None
tokenizer = None

# Idle-unload handling
# If the model hasn't been used for this many seconds, it will be unloaded to free memory.
IDLE_UNLOAD_SECONDS = 30 * 60  # 30 minutes
_last_used = None
_model_lock = threading.RLock()
_unloader_thread = None

# CLIP image-embedding model (Style Match) — lazily loaded like the text model.
clip_model = None
clip_processor = None
_clip_last_used = None
_clip_lock = threading.RLock()

_download_status = {
    "status": "idle",
    "progress": 0,
    "total": 0,
    "error": None
}


def _embedding_model_snapshot_download(**kwargs):
    if MODEL_CACHE_PATH:
        logger.info(f"Using embedding model cache path: {MODEL_CACHE_PATH}")
        kwargs["cache_dir"] = MODEL_CACHE_PATH
    return snapshot_download(repo_id=TEXT_EMBEDDING_MODEL_ID, **kwargs)


class DownloadProgressTracker(tqdm.tqdm):
    # Statische Zähler für den gesamten Prozess
    global_bytes_downloaded = 0
    global_total_size = 0
    
    def __init__(self, *args, **kwargs):
        # 1. Mute: Die Ausgabe geht ins Nichts (devnull)
        kwargs['file'] = open(os.devnull, 'w')
        kwargs.pop('name', None)
        
        # Original init aufrufen
        super().__init__(*args, **kwargs)

    def update(self, n=1):
        # Interne Logik von tqdm weiterlaufen lassen (für Timings etc.)
        super().update(n)
        
        # 2. Daten abgreifen
        # Wir filtern auf Bytes, um nicht Dateianzahl-Balken mitzuzählen
        if n > 0 and self.unit in ['B', 'b', None]:
             with _counter_lock:
                DownloadProgressTracker.global_bytes_downloaded += n
                
                # GUI Status Update
                with _download_lock:
                    current = DownloadProgressTracker.global_bytes_downloaded
                    total = DownloadProgressTracker.global_total_size
                    
                    # Cap auf 100% (falls tqdm etwas überschießt)
                    if total > 0 and current > total:
                        current = total
                    
                    _download_status["progress"] = current


def get_download_status():
    with _download_lock:
        return _download_status

_download_thread = None
_download_lock = threading.Lock()
_counter_lock = threading.Lock()


def _download_embedding_model_thread():
    global _download_status
    with _download_lock:
        if _download_status["status"] == "downloading":
            logger.warning("Download already in progress.")
            return

    logger.info("Starting text embedding model download in background thread.")

    try:
        api = HfApi()
        model_info = api.model_info(TEXT_EMBEDDING_MODEL_ID, files_metadata=True)
        total_size = sum(f.size for f in model_info.siblings if f.size)

        DownloadProgressTracker.global_total_size = total_size
        DownloadProgressTracker.global_bytes_downloaded = 0

        with _download_lock:
            _download_status = {
                "status": "downloading",
                "progress": 0,
                "total": total_size,
                "error": None,
                "unit": "B"
            }

        path = _embedding_model_snapshot_download(
            # tqdm_class=DownloadProgressTracker
        )

        with _download_lock:
            _download_status["status"] = "completed"
        logger.info(f"Text embedding model downloaded to {path}")
    except Exception as e:
        logger.error(f"Error downloading text embedding model in background: {e}", exc_info=True)
        with _download_lock:
            _download_status["status"] = "error"
            _download_status["error"] = str(e)


def start_download_embedding_model():
    global _download_thread
    with _download_lock:
        if _download_thread and _download_thread.is_alive():
            logger.warning("Download thread is already running.")
            return
        _download_thread = threading.Thread(target=_download_embedding_model_thread)
        _download_thread.daemon = True
        _download_thread.start()


def _set_last_used():
    global _last_used
    _last_used = datetime.datetime.now(datetime.timezone.utc)


def _needs_unload():
    if _last_used is None:
        return False
    delta = datetime.datetime.now(datetime.timezone.utc) - _last_used
    return delta.total_seconds() >= IDLE_UNLOAD_SECONDS


def load_model():
    """Load the Hugging Face text embedding model (idempotent)."""
    global model, tokenizer
    with _model_lock:
        if model is not None:
            _set_last_used()
            return

        try:
            logger.info(f"Trying to load text embedding model from cache: {TEXT_EMBEDDING_MODEL_ID}")

            try:
                cached_model_dir = _embedding_model_snapshot_download(
                    local_files_only=not FETCH_MODELS,
                )

                logger.info(f"Checking for cached model at: {cached_model_dir}")

                if os.path.isdir(cached_model_dir):
                    logger.info(f"Loading text embedding model from directory: {cached_model_dir}")
                    tok = AutoTokenizer.from_pretrained(cached_model_dir, padding_side="left")
                    model_dtype = torch.float16 if TORCH_DEVICE in ("cuda", "mps") else torch.float32
                    model_obj = AutoModel.from_pretrained(cached_model_dir, torch_dtype=model_dtype)

                    try:
                        model_obj.to(TORCH_DEVICE)
                        logger.info(f"Text embedding model moved to {TORCH_DEVICE}")
                    except Exception as e:
                        logger.warning(f"Failed to move text embedding model to {TORCH_DEVICE}: {e}.")

                    model_obj.eval()
                    model = model_obj
                    tokenizer = tok
                    _set_last_used()
                    logger.info(
                        f"Loaded text embedding model: {TEXT_EMBEDDING_MODEL_ID} "
                        f"(key={EMBEDDING_MODEL_KEY}, pooling={TEXT_EMBEDDING_POOLING}, "
                        f"max_length={TEXT_EMBEDDING_MAX_LENGTH})"
                    )
                else:
                    raise FileNotFoundError("Text embedding model cache directory not found")

            except Exception as e:
                if FETCH_MODELS:
                    logger.warning(f"Failed to load text embedding model from cache or download. This can happen if the model has not fully downloaded, is corrupted, or if there is a configuration issue. The error was: {e}", exc_info=True)
                else:
                    logger.warning(
                        "Failed to load text embedding model from local cache. If the model has not been downloaded yet, "
                        "start the server with --fetch-models to enable downloading. "
                        f"The error was: {e}",
                        exc_info=True
                    )

        except Exception as e:
            logger.error(f"Failed to load text embedding model (lazy): {e}", exc_info=True)
            raise



def unload_model():
    """Unload the loaded model to free GPU/CPU memory."""
    global model, tokenizer
    with _model_lock:
        if model is None and tokenizer is None:
            return

        logger.info("Unloading text embedding model due to inactivity...")
        try:
            # If the model is a torch module, try moving it to cpu and delete the reference.
            try:
                if hasattr(model, "to"):
                    model.to("cpu")
            except Exception:
                pass

            model = None
            tokenizer = None

            # Best-effort free memory for CUDA
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

            # Force a GC pass
            gc.collect()
            logger.info("Unloaded text embedding model.")
        except Exception as e:
            logger.warning(f"Error while unloading model: {e}")


def _idle_unloader_loop():
    """Background thread which periodically checks whether the model should be unloaded."""
    global _unloader_thread
    logger.info("Starting server_lifecycle idle unloader thread")
    try:
        while True:
            time.sleep(60)
            try:
                if _needs_unload():
                    unload_model()
                if _clip_needs_unload():
                    unload_clip_model()
            except Exception:
                logger.exception("Error checking/unloading model in background thread")
    finally:
        logger.info("Server_lifecycle idle unloader thread exiting")


def _ensure_unloader_thread():
    global _unloader_thread
    if _unloader_thread is None or not _unloader_thread.is_alive():
        _unloader_thread = threading.Thread(target=_idle_unloader_loop, daemon=True, name="server_lifecycle_unloader")
        _unloader_thread.start()


# ---------------------------------------------------------------------------
# Pooling strategies
# Each function takes (last_hidden_states, attention_mask) and returns the
# batch of sentence vectors before L2 normalisation.
# ---------------------------------------------------------------------------

def _last_token_pool(last_hidden_states, attention_mask):
    """Last non-padding token – used by decoder-style models (Qwen3-Embedding)."""
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


def _cls_pool(last_hidden_states, attention_mask):
    """CLS token (position 0) – used by encoder-style models (BGE-M3)."""
    return last_hidden_states[:, 0]


def _mean_pool(last_hidden_states, attention_mask):
    """Attention-masked mean – used by E5-style models."""
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


_POOL_FN = {
    "last_token": _last_token_pool,
    "cls": _cls_pool,
    "mean": _mean_pool,
}


def _format_embedding_input(text, input_type):
    """Prepend an instruction prefix for query texts when the model expects one."""
    if input_type == "query" and TEXT_EMBEDDING_QUERY_INSTRUCTION and not text.startswith("Instruct:"):
        return f"Instruct: {TEXT_EMBEDDING_QUERY_INSTRUCTION}\nQuery: {text}"
    return text


def embed_texts(texts, input_type="document"):
    """Encode texts into L2-normalised embedding vectors.

    input_type: "query" or "document" – controls whether the instruction prefix
    is prepended (for models that support it, e.g. Qwen3-Embedding).
    """
    if isinstance(texts, str):
        texts = [texts]

    if not texts:
        return []

    texts = [str(text) for text in texts if text is not None]
    if not texts:
        return []

    load_model()
    _ensure_unloader_thread()
    if model is None or tokenizer is None:
        logger.error("Text embedding model not initialized.")
        return None

    input_texts = [_format_embedding_input(text, input_type) for text in texts]
    pool_fn = _POOL_FN.get(TEXT_EMBEDDING_POOLING, _last_token_pool)

    def _run_inference(device):
        batch = tokenizer(
            input_texts,
            max_length=TEXT_EMBEDDING_MAX_LENGTH,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            outputs = model.to(device)(**batch)
            embeddings = pool_fn(outputs.last_hidden_state, batch["attention_mask"])
            return F.normalize(embeddings, p=2, dim=1).cpu().numpy()

    try:
        result = _run_inference(TORCH_DEVICE)
        _set_last_used()
        return result
    except Exception as e:
        if TORCH_DEVICE != "cpu" and ("out of memory" in str(e).lower() or "mps" in str(e).lower()):
            logger.warning(f"Inference on {TORCH_DEVICE} failed ({e}), retrying on CPU.")
            try:
                result = _run_inference("cpu")
                _set_last_used()
                return result
            except Exception as cpu_e:
                logger.error(f"Failed to generate text embeddings on CPU fallback: {cpu_e}", exc_info=True)
                return None
        logger.error(f"Failed to generate text embeddings: {e}", exc_info=True)
        return None


def embed_query(text):
    embeddings = embed_texts([text], input_type="query")
    if embeddings is None or len(embeddings) == 0:
        return None
    return embeddings[0]


def embed_document(text):
    embeddings = embed_texts([text], input_type="document")
    if embeddings is None or len(embeddings) == 0:
        return None
    return embeddings[0]


def get_model():
    """Return the model, loading it lazily if needed."""
    load_model()
    _ensure_unloader_thread()
    return model


def get_processor():
    """Backward-compatible no-op; metadata embeddings do not use an image processor."""
    return None


def get_tokenizer():
    load_model()
    _ensure_unloader_thread()
    return tokenizer

# ---------------------------------------------------------------------------
# CLIP image embeddings (Style Match)
# The CLIP model is loaded lazily and unloaded on the same idle schedule as the
# text-embedding model to respect the 8 GB memory budget on the RPi.
# ---------------------------------------------------------------------------

def _clip_snapshot_download(**kwargs):
    if CLIP_MODEL_CACHE_PATH:
        kwargs["cache_dir"] = CLIP_MODEL_CACHE_PATH
    return snapshot_download(repo_id=CLIP_MODEL_ID, **kwargs)


def _set_clip_last_used():
    global _clip_last_used
    _clip_last_used = datetime.datetime.now(datetime.timezone.utc)


def _clip_needs_unload():
    if clip_model is None or _clip_last_used is None:
        return False
    delta = datetime.datetime.now(datetime.timezone.utc) - _clip_last_used
    return delta.total_seconds() >= IDLE_UNLOAD_SECONDS


def load_clip_model():
    """Load the CLIP image model (idempotent). Returns True on success."""
    global clip_model, clip_processor
    with _clip_lock:
        if clip_model is not None:
            _set_clip_last_used()
            return True
        try:
            cached_dir = _clip_snapshot_download(local_files_only=not FETCH_MODELS)
            from transformers import CLIPImageProcessor, CLIPModel

            processor = CLIPImageProcessor.from_pretrained(cached_dir)
            model_obj = CLIPModel.from_pretrained(cached_dir)
            try:
                model_obj.to(TORCH_DEVICE)
            except Exception as e:
                logger.warning(f"Failed to move CLIP model to {TORCH_DEVICE}: {e}.")
            model_obj.eval()
            clip_model = model_obj
            clip_processor = processor
            _set_clip_last_used()
            logger.info(f"Loaded CLIP model: {CLIP_MODEL_ID} (device={TORCH_DEVICE})")
            return True
        except Exception as e:
            logger.error(f"Failed to load CLIP model {CLIP_MODEL_ID}: {e}", exc_info=True)
            clip_model = None
            clip_processor = None
            return False


def unload_clip_model():
    """Unload the CLIP model to free memory (idle schedule)."""
    global clip_model, clip_processor
    with _clip_lock:
        if clip_model is None and clip_processor is None:
            return
        logger.info("Unloading CLIP model due to inactivity...")
        try:
            try:
                if hasattr(clip_model, "to"):
                    clip_model.to("cpu")
            except Exception:
                pass
            clip_model = None
            clip_processor = None
            gc.collect()
            logger.info("Unloaded CLIP model.")
        except Exception as e:
            logger.warning(f"Error while unloading CLIP model: {e}")


def get_clip_model():
    """Return the CLIP model, loading it lazily if needed (None on failure)."""
    if load_clip_model():
        _ensure_unloader_thread()
        return clip_model
    return None


def embed_image(image_bytes):
    """Embed one image (current-look render) into an L2-normalized CLIP vector.

    Returns a flat numpy array of CLIP_EMBEDDING_DIMENSION floats, or None on
    failure. Preprocessing is the standard CLIP transform (resize + center
    crop + rescale/normalize) applied by the CLIPImageProcessor.
    """
    if not image_bytes:
        return None
    model_obj = get_clip_model()
    if model_obj is None or clip_processor is None:
        logger.error("CLIP model not initialized; cannot embed image.")
        return None

    try:
        from PIL import Image

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        logger.error(f"Failed to decode image for CLIP embedding: {e}")
        return None

    device = TORCH_DEVICE if model_obj.device.type == TORCH_DEVICE else str(model_obj.device)

    def _run_inference(target_device):
        inputs = clip_processor(images=image, return_tensors="pt").to(target_device)
        with torch.no_grad():
            features = model_obj.get_image_features(**inputs)
            return F.normalize(features, p=2, dim=-1).squeeze(0).cpu().numpy()

    try:
        result = _run_inference(device)
        _set_clip_last_used()
        return result
    except Exception as e:
        if "out of memory" in str(e).lower() or "mps" in str(e).lower():
            logger.warning(f"CLIP inference on {device} failed ({e}), retrying on CPU.")
            try:
                result = _run_inference("cpu")
                _set_clip_last_used()
                return result
            except Exception as cpu_e:
                logger.error(f"CLIP CPU fallback failed: {cpu_e}", exc_info=True)
                return None
        logger.error(f"Failed to embed image with CLIP: {e}", exc_info=True)
        return None


def write_pid_file():
    with open(PID_FILE_PATH, "w") as f:
        f.write(str(os.getpid()))

def remove_pid_file():
    try:
        os.remove(PID_FILE_PATH)
    except FileNotFoundError:
        pass

def write_ok_file():
    with open(OK_FILE_PATH, "w") as f:
        f.write("OK\n")

def remove_ok_file():
    try:
        os.remove(OK_FILE_PATH)
    except FileNotFoundError:
        pass

def request_shutdown():
    logger.info("Shutdown request received")
    time.sleep(1) # Give time for the response to be sent
    os.kill(os.getpid(), signal.SIGINT)

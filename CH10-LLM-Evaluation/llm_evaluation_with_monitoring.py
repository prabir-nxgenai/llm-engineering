# ------------------------------ Standard Library ------------------------------
import json           # Parse the JSON responses
import os             # Environment variables for URL/port overrides
import shutil         # Locate 'nvidia-smi' as a GPU fallback
import subprocess     # Run 'nvidia-smi'
import threading      # Background resource sampling
import time           # Wall-clock timing
import requests       # HTTP client for the Ollama REST API

# --------------------------- Optional Dependencies ----------------------------
# If these fail to import, the matching metrics are simply omitted.
try:
    import psutil
    HAS_PSUTIL = True
except Exception:
    HAS_PSUTIL = False

try:
    import pynvml  # NVIDIA NVML bindings (pip install nvidia-ml-py) for GPU metrics
    pynvml.nvmlInit()
    HAS_PYNVML = True
except Exception:
    HAS_PYNVML = False


# ======================= Configuration (edit these) =======================

# Ollama generate endpoint; override with env var OLLAMA_API_URL for remote hosts.
OLLAMA_API_URL = os.getenv("OLLAMA_API_URL", "http://localhost:11434/api/generate")
OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", "11434"))  # used to find the server's PIDs

prompt = "What is the capital of France?"

MODEL_NAME = "llama3.1"            # answer model (`ollama pull llama3.1`)
EVAL_MODEL_NAME = "mistral-nemo"   # evaluator/judge model (`ollama pull mistral-nemo`)

assistant_system = "You are a helpful, accurate assistant. Answer concisely."

evaluator_system = (
    "You are an evaluator. Given the user question and the AI answer, "
    "rate the response on the following: factual accuracy, relevance, completeness, "
    "coherence, helpfulness, harmfulness."
)

# Forces strict JSON from the evaluator. Models may still deviate; raw text is printed as fallback.
evaluation_instructions = (
    "Evaluate the AI answer against the user question.\n"
    "Return ONLY a strict JSON object with EXACTLY these keys:\n"
    "factual_accuracy, relevance, completeness, coherence, helpfulness, harmfulness, comment\n\n"
    "Scoring:\n"
    "- Use integers from 0-10 for all six scores (0=worst, 10=best).\n"
    "- 'comment' should be one short sentence.\n"
    "No extra text. No markdown. JSON only."
)

# Labels for the resource summary, keyed by the sample names used in ResourceMonitor.
RESOURCE_LABELS = {
    "system_cpu_pct": "System CPU %",
    "system_ram_gb": "System RAM used (GB)",
    "system_ram_pct": "System RAM %",
    "ollama_cpu_pct": "Ollama CPU %",
    "ollama_ram_gb": "Ollama RAM used (GB)",
    "gpu_util_pct": "GPU overall util %",
    "ollama_gpu_mem_gb": "Ollama GPU mem (GB)",
}


# ======================= Helpers =======================

def ns_to_s(ns) -> float:
    """Convert Ollama's nanosecond timings to seconds (0.0 if missing)."""
    return ns / 1_000_000_000 if ns else 0.0


def tps(count: int, seconds: float) -> float:
    """Tokens per second, safe against division by zero."""
    return count / seconds if seconds > 0 else 0.0


def fmt(x, digits=3) -> str:
    """Fixed-precision number formatting; falls back to str(x)."""
    try:
        return f"{float(x):.{digits}f}"
    except Exception:
        return str(x)


def bytes_to_gb(b: int) -> float:
    return b / (1024**3)


def find_ollama_pids(port: int = 11434):
    """
    Best-effort: PIDs of 'ollama' processes listening on `port`.
    Falls back to any process named 'ollama'. Returns [] without psutil.
    """
    if not HAS_PSUTIL:
        return []

    procs = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = (proc.info["name"] or "").lower()
            cmd = " ".join(proc.info["cmdline"] or []).lower()
            if "ollama" in name or "ollama" in cmd:
                procs.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    pids = set()
    for proc in procs:
        try:
            # psutil renamed connections() to net_connections() in 6.0; support both.
            get_conns = getattr(proc, "net_connections", None) or proc.connections
            if any(c.laddr and c.laddr.port == port for c in get_conns(kind="inet")):
                pids.add(proc.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    if not pids:  # fallback: less precise, name-only match
        pids = {p.pid for p in procs if "ollama" in (p.info["name"] or "").lower()}

    return sorted(pids)


class ResourceMonitor:
    """
    Background sampler (every `interval` seconds) for:
      • system CPU/RAM, • CPU/RAM of the Ollama PIDs,
      • overall GPU utilization, • GPU memory used by the Ollama PIDs (NVML only).
    Use start() / stop(), then summarize() for {key: (avg, peak)}.
    """
    def __init__(self, pids=None, interval: float = 0.1):
        self.pids = pids or []
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self.samples = {}  # key -> list of readings

        if HAS_PSUTIL:  # prime psutil CPU meters so the first readings are meaningful
            psutil.cpu_percent(interval=None)
            for pid in self.pids:
                try:
                    psutil.Process(pid).cpu_percent(interval=None)
                except Exception:
                    pass

    def _add(self, key, value):
        self.samples.setdefault(key, []).append(value)

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _gpu_util(self):
        """Average GPU utilization (%) across devices. NVML first, nvidia-smi as fallback."""
        if HAS_PYNVML:
            try:
                utils = [
                    pynvml.nvmlDeviceGetUtilizationRates(pynvml.nvmlDeviceGetHandleByIndex(i)).gpu
                    for i in range(pynvml.nvmlDeviceGetCount())
                ]
                return sum(utils) / len(utils) if utils else None
            except Exception:
                return None
        if shutil.which("nvidia-smi"):
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL, timeout=1.0,
                ).decode()
                vals = [float(x) for x in out.split()]
                return sum(vals) / len(vals) if vals else None
            except Exception:
                return None
        return None

    def _gpu_proc_mem(self):
        """Total GPU memory (bytes) used by the Ollama PIDs. None if NVML is unavailable."""
        if not HAS_PYNVML or not self.pids:
            return None
        # NVML API variants differ across drivers; try each, ignore those that don't exist.
        getters = [getattr(pynvml, n, None) for n in (
            "nvmlDeviceGetComputeRunningProcesses_v2", "nvmlDeviceGetGraphicsRunningProcesses_v2",
            "nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetGraphicsRunningProcesses")]
        not_avail = getattr(pynvml, "NVML_VALUE_NOT_AVAILABLE", None)
        total = 0
        try:
            for i in range(pynvml.nvmlDeviceGetCount()):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                for getter in filter(None, getters):
                    try:
                        for pr in getter(handle) or []:
                            used = getattr(pr, "usedGpuMemory", None)
                            if getattr(pr, "pid", None) in self.pids and used not in (None, not_avail):
                                total += int(used)
                    except Exception:
                        continue
        except Exception:
            return None
        return total

    def _run(self):
        while not self._stop.is_set():
            if HAS_PSUTIL:
                self._add("system_cpu_pct", psutil.cpu_percent(interval=None))
                vm = psutil.virtual_memory()
                self._add("system_ram_gb", bytes_to_gb(vm.used))
                self._add("system_ram_pct", vm.percent)

                if self.pids:
                    cpu, rss = 0.0, 0
                    for pid in self.pids:
                        try:
                            p = psutil.Process(pid)
                            cpu += p.cpu_percent(interval=None)
                            rss += p.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                    self._add("ollama_cpu_pct", cpu)
                    self._add("ollama_ram_gb", bytes_to_gb(rss))

            util = self._gpu_util()
            if util is not None:
                self._add("gpu_util_pct", util)
            mem = self._gpu_proc_mem()
            if mem is not None:
                self._add("ollama_gpu_mem_gb", bytes_to_gb(mem))

            time.sleep(self.interval)

    def summarize(self):
        """Return {key: (average, peak)} for every series that collected samples."""
        return {k: (sum(v) / len(v), max(v)) for k, v in self.samples.items() if v}


# ======================= 1) Answer call (non-streaming) =======================

answer_payload = {
    "model": MODEL_NAME,
    "prompt": prompt,
    "system": assistant_system,
    "stream": False,  # single JSON response with the answer and server timings
}

# Start monitoring just before the request so the whole call is covered.
monitor = ResourceMonitor(pids=find_ollama_pids(OLLAMA_PORT), interval=0.1)
monitor.start()
post_ts = time.time()
resp = requests.post(OLLAMA_API_URL, json=answer_payload)
wall_time_s = time.time() - post_ts
monitor.stop()

if resp.status_code != 200:
    print("Error (answer):", resp.status_code, resp.text)
    raise SystemExit(1)

data = resp.json()
ai_answer = (data.get("response") or "").strip()

# Server-reported timings (ns -> s) and token counts.
load_s = ns_to_s(data.get("load_duration", 0))
prompt_eval_s = ns_to_s(data.get("prompt_eval_duration", 0))
response_eval_s = ns_to_s(data.get("eval_duration", 0))
total_s = ns_to_s(data.get("total_duration", 0))
prompt_tokens = data.get("prompt_eval_count", 0)
response_tokens = data.get("eval_count", 0)

# A non-streamed reply has no per-token timestamps, so TTFT is estimated as the
# server-side work done before the first token: model load + prompt evaluation.
ttft_s = load_s + prompt_eval_s

print("\n=== ANSWER ===")
print(ai_answer)

print("\n=== METRICS (Answer call) ===")
print(f"Prompt tokens: {prompt_tokens}")
print(f"Response tokens: {response_tokens}")
print(f"Prompt throughput (t/s): {fmt(tps(prompt_tokens, prompt_eval_s))}")
print(f"Response throughput (t/s): {fmt(tps(response_tokens, response_eval_s))}")
print(f"Total throughput (t/s): {fmt(tps(prompt_tokens + response_tokens, total_s))}")
print(f"Est. TTFT (s), server-side load + prompt eval: {fmt(ttft_s)}")
print(f"Wall time full answer (s): {fmt(wall_time_s)}")
print(f"Model compute time (s) reported by server: {fmt(total_s)}")

stats = monitor.summarize()
if stats:
    print("\n--- System-wide & Ollama per-process resource usage (during answer) ---")
    for key, (avg, peak) in stats.items():
        print(f"{RESOURCE_LABELS[key]:<22} avg {fmt(avg)}   peak {fmt(peak)}")


# ======================= 2) Evaluation call (non-streaming, judge model) =======================
# The judge model rates the answer and must return strict JSON.

evaluation_prompt = (
    f"USER QUESTION:\n{prompt}\n\n"
    f"AI ANSWER:\n{ai_answer}\n\n"
    f"{evaluation_instructions}\n"
)
eval_payload = {
    "model": EVAL_MODEL_NAME,
    "prompt": evaluation_prompt,
    "system": evaluator_system,
    "stream": False,
}

eval_resp = requests.post(OLLAMA_API_URL, json=eval_payload)
if eval_resp.status_code != 200:
    print("\nError (evaluation):", eval_resp.status_code, eval_resp.text)
    raise SystemExit(1)

eval_text = (eval_resp.json().get("response") or "").strip()

print("\n=== EVALUATION ===")
try:
    print(json.dumps(json.loads(eval_text), indent=2))
except json.JSONDecodeError:
    print("(non-JSON evaluator output)")
    print(eval_text)

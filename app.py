import os
import sys
import multiprocessing

# Esecuzione immediata di freeze_support per multiprocessing (PyInstaller Windows)
multiprocessing.freeze_support()

# Gestione modalità --noconsole: sys.stdout e sys.stderr possono essere None
class _SafeNullStream:
    def write(self, text):
        pass
    def flush(self):
        pass
    def isatty(self):
        return False

if sys.stdout is None:
    try:
        sys.stdout = open(os.devnull, 'w', encoding='utf-8')
    except Exception:
        sys.stdout = _SafeNullStream()

if sys.stderr is None:
    try:
        sys.stderr = open(os.devnull, 'w', encoding='utf-8')
    except Exception:
        sys.stderr = _SafeNullStream()

# Disabilita rigorosamente chiamate di rete verso Hugging Face Hub (modalità 100% offline)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Costante univoca per il nome dell'applicazione (tenere allineata con build_app.py)
APP_NAME = "RicercADA"

import re
import json
import time
import gc
import socket
import shutil
import sqlite3
import logging
import threading
import subprocess
import webbrowser
import secrets
import urllib.request
import atexit
from http.server import HTTPServer, BaseHTTPRequestHandler
from logging.handlers import RotatingFileHandler
from contextlib import closing
from functools import lru_cache
import numpy as np
import faiss
import ijson
import snowballstemmer
from flask import Flask, request, jsonify, render_template, redirect

# Token casuale crittografico per la chiusura sicura (/shutdown)
SHUTDOWN_TOKEN = secrets.token_hex(16)

# Helper percorsi: read-only vs writable
def resource_path(relative_path: str) -> str:
    """Restituisce il percorso assoluto per risorse in sola lettura (sys._MEIPASS quando frozen o cartella sorgente)."""
    base_path = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)

def data_dir() -> str:
    """Restituisce la cartella scrivibile dell'applicazione (%LOCALAPPDATA%\\RicercADA o fallback ~/.ricercada)."""
    local_app_data = os.environ.get('LOCALAPPDATA')
    if local_app_data:
        base = os.path.join(local_app_data, APP_NAME)
    else:
        base = os.path.join(os.path.expanduser('~'), f".{APP_NAME.lower()}")
    os.makedirs(base, exist_ok=True)
    return base

# Cartella dati scrivibile per database, indici e log
APP_DATA_DIR = data_dir()
DB_PATH = os.path.join(APP_DATA_DIR, "inapp_cache.db")
FAISS_INDEX_FILE = os.path.join(APP_DATA_DIR, "ada_index.faiss")
EMBEDDINGS_IDS_FILE = os.path.join(APP_DATA_DIR, "inapp_embeddings_ids.json")
API_DIR = os.path.join(APP_DATA_DIR, "API")
TEMP_STREAM_FILE = os.path.join(APP_DATA_DIR, "temp_inapp_stream.json")
PORT_FILE = os.path.join(APP_DATA_DIR, f"{APP_NAME.lower()}.port")
LOCK_FILE = os.path.join(APP_DATA_DIR, f"{APP_NAME.lower()}.lock")
INAPP_API_BASE = "https://atlantelavoro.inapp.org/api/v2"
EXTRA_DB_PATH = os.path.join(APP_DATA_DIR, "atlante_extra.db")

# B.1 Configurazione logging: basicConfig su console e rotativo su ricercada.log PRIMA di qualsiasi operazione
LOG_FILE = os.path.join(APP_DATA_DIR, f"{APP_NAME.lower()}.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
_early_file_handler = RotatingFileHandler(
    LOG_FILE, maxBytes=2 * 1024 * 1024, backupCount=2, encoding="utf-8"
)
_early_file_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
logging.getLogger().addHandler(_early_file_handler)
logging.info(f"Logging inizializzato. File di log: {LOG_FILE}")

def is_pid_alive(pid: int) -> bool:
    """Verifica se un processo con dato PID è attivo nel sistema operativo (Windows/POSIX)."""
    if not pid or pid <= 0:
        return False
    if os.name == 'nt':
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            SYNCHRONIZE = 0x00100000
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, pid)
            if not handle:
                return False
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                STILL_ACTIVE = 259
                is_active = (exit_code.value == STILL_ACTIVE)
                kernel32.CloseHandle(handle)
                return is_active
            kernel32.CloseHandle(handle)
            return False
        except Exception:
            return False
    else:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

def is_instance_ready(port: int) -> bool:
    """Verifica se l'endpoint /health risponde con status: ok."""
    try:
        url = f"http://127.0.0.1:{port}/health"
        req = urllib.request.Request(url, headers={'User-Agent': APP_NAME})
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode('utf-8'))
                if data.get("status") == "ok":
                    return True
    except Exception:
        pass
    return False

def is_instance_starting(port: int) -> bool:
    """Verifica se l'endpoint /health risponde con status: starting."""
    try:
        url = f"http://127.0.0.1:{port}/health"
        req = urllib.request.Request(url, headers={'User-Agent': APP_NAME})
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode('utf-8'))
                if data.get("status") in ("starting", "ok"):
                    return True
    except Exception:
        pass
    return False

def check_single_instance_and_wait_or_exit():
    """
    Rileva se un'istanza è già attiva o in fase di avvio.
    - Se già attiva (status 'ok'): apre il browser ed esce subito.
    - Se in fase di avvio (lock file o status 'starting'): attende fino a 90s, poi apre il browser ed esce.
    """
    target_port = None
    if os.path.exists(PORT_FILE):
        try:
            with open(PORT_FILE, 'r', encoding='utf-8') as pf:
                val = pf.read().strip()
                if val.isdigit():
                    target_port = int(val)
        except Exception:
            pass

    # Se risponde già 'ok', esci all'istante
    if target_port and is_instance_ready(target_port):
        active_url = f"http://127.0.0.1:{target_port}"
        logging.info(f"Rilevata istanza già pronta di {APP_NAME} su {active_url}. Apertura browser ed uscita.")
        webbrowser.open(active_url)
        sys.exit(0)

    # Verifica se una prima istanza è in fase di avvio
    is_starting = False
    lock_pid = None
    if os.path.exists(LOCK_FILE):
        try:
            with open(LOCK_FILE, 'r', encoding='utf-8') as lf:
                ldata = json.load(lf)
                lock_pid = ldata.get("pid")
                if not target_port and ldata.get("port"):
                    target_port = ldata.get("port")
            if lock_pid and is_pid_alive(lock_pid):
                is_starting = True
        except Exception:
            pass

    if not is_starting and target_port and is_instance_starting(target_port):
        is_starting = True

    if is_starting:
        logging.info(f"Rilevata prima istanza in fase di avvio (PID {lock_pid}, porta {target_port}). Attesa fino a 90s...")
        t0 = time.time()
        while time.time() - t0 < 90:
            time.sleep(1)
            if not target_port and os.path.exists(PORT_FILE):
                try:
                    with open(PORT_FILE, 'r', encoding='utf-8') as pf:
                        v = pf.read().strip()
                        if v.isdigit(): target_port = int(v)
                except Exception:
                    pass
            if target_port and is_instance_ready(target_port):
                break
            if lock_pid and not is_pid_alive(lock_pid):
                # La prima istanza è terminata inaspettatamente
                break

        final_port = target_port or 5000
        active_url = f"http://127.0.0.1:{final_port}"
        logging.info(f"Prima istanza pronta o timeout raggiunto. Apertura browser su {active_url} ed uscita.")
        webbrowser.open(active_url)
        sys.exit(0)

    # Se c'era un lock file obsoleto di un processo terminato, rimuovilo
    if os.path.exists(LOCK_FILE):
        try:
            os.remove(LOCK_FILE)
        except Exception:
            pass

LOADING_HTML = """<!DOCTYPE html>
<html lang="it">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Avvio di RicercADA...</title>
    <style>
        :root {
            --primary: #1d4ed8;
            --primary-light: #eff6ff;
            --bg: #f8fafc;
            --card-bg: #ffffff;
            --text-main: #0f172a;
            --text-muted: #64748b;
            --border: #e2e8f0;
        }
        @media (prefers-color-scheme: dark) {
            :root {
                --primary: #3b82f6;
                --primary-light: rgba(59, 130, 246, 0.15);
                --bg: #0f172a;
                --card-bg: #1e293b;
                --text-main: #f8fafc;
                --text-muted: #94a3b8;
                --border: #334155;
            }
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg);
            color: var(--text-main);
            margin: 0;
            display: flex;
            align-items: center;
            justify-content: center;
            min-height: 100vh;
            padding: 20px;
            box-sizing: border-box;
        }
        .splash-card {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 20px;
            padding: 40px 36px;
            max-width: 480px;
            width: 100%;
            text-align: center;
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.1), 0 8px 10px -6px rgba(0, 0, 0, 0.05);
            animation: fadeIn 0.3s ease-out;
        }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .logo-badge {
            display: inline-block;
            background: var(--primary-light);
            color: var(--primary);
            font-size: 0.85rem;
            font-weight: 700;
            padding: 4px 12px;
            border-radius: 999px;
            margin-bottom: 16px;
            letter-spacing: 0.5px;
        }
        h1 {
            font-size: 1.6rem;
            margin: 0 0 10px 0;
            color: var(--text-main);
            letter-spacing: -0.5px;
        }
        p {
            color: var(--text-muted);
            font-size: 0.95rem;
            line-height: 1.5;
            margin: 0 0 28px 0;
        }
        .spinner-wrapper {
            margin: 20px auto 28px auto;
            display: flex;
            justify-content: center;
        }
        .spinner {
            width: 44px;
            height: 44px;
            border: 3.5px solid var(--border);
            border-top-color: var(--primary);
            border-radius: 50%;
            animation: spin 0.85s linear infinite;
        }
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
        .progress-indicator {
            font-size: 0.82rem;
            color: var(--text-muted);
            background: var(--bg);
            border: 1px solid var(--border);
            padding: 8px 14px;
            border-radius: 10px;
            display: inline-block;
        }
    </style>
</head>
<body>
    <div class="splash-card">
        <span class="logo-badge">Atlante Lavoro INAPP</span>
        <h1>RicercADA si sta avviando...</h1>
        <p>Inizializzazione dell'archivio delle professioni e dei modelli semantici locali in corso.</p>
        <div class="spinner-wrapper">
            <div class="spinner"></div>
        </div>
        <div class="progress-indicator" id="statusLabel">Caricamento componenti in corso...</div>
        <div id="timeoutWarning" style="display:none; margin-top: 20px; padding: 12px 16px; border-radius: 10px; background: rgba(234, 179, 8, 0.15); border: 1px solid #eab308; color: var(--text-main); font-size: 0.88rem; text-align: left; line-height: 1.5;">
            <strong>⚠️ L'avvio sta richiedendo più del previsto.</strong><br>
            Se il processo sembra bloccato, puoi consultare il file di log dettagliato:<br>
            <code style="word-break: break-all; background: var(--bg); padding: 3px 6px; border-radius: 4px; display: inline-block; margin-top: 4px; font-size: 0.82rem;">%LOCALAPPDATA%\\RicercADA\\ricercada.log</code>
        </div>
    </div>
    <script>
        const startTime = Date.now();
        async function checkReady() {
            const elapsed = (Date.now() - startTime) / 1000;
            if (elapsed >= 90) {
                const warnBox = document.getElementById('timeoutWarning');
                if (warnBox && warnBox.style.display !== 'block') {
                    warnBox.style.display = 'block';
                }
                const statusLbl = document.getElementById('statusLabel');
                if (statusLbl) {
                    statusLbl.textContent = 'Avvio prolungato in corso...';
                }
            }
            try {
                const res = await fetch('/health');
                if (res.ok) {
                    const data = await res.json();
                    if (data.status === 'ok') {
                        document.getElementById('statusLabel').textContent = 'Pronto! Apertura applicazione...';
                        window.location.reload();
                        return;
                    }
                }
            } catch (e) {}
            setTimeout(checkReady, 800);
        }
        setTimeout(checkReady, 800);
    </script>
</body>
</html>"""

class _LoadingHTTPHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/health':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(b'{"status": "starting", "app": "RicercADA"}')
        elif self.path == '/favicon.ico':
            self.send_response(204)
            self.end_headers()
        else:
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(LOADING_HTML.encode('utf-8'))
    def log_message(self, format, *args):
        pass

def start_loading_server(port: int):
    """Avvia un server HTTP minimale per servire la pagina di caricamento."""
    try:
        class _CustomHTTPServer(HTTPServer):
            allow_reuse_address = True

        server = _CustomHTTPServer(('127.0.0.1', port), _LoadingHTTPHandler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        return server
    except Exception as e:
        logging.warning(f"Impossibile avviare server di caricamento minimale: {e}")
        return None

def stop_loading_server(server):
    """Arresta e chiude il server di caricamento minimale liberando la porta."""
    if server:
        try:
            server.shutdown()
            server.server_close()
        except Exception as e:
            logging.warning(f"Errore arresto server minimale: {e}")

# B.2 Modello linguistico offline (nessun ripiego su MODEL_NAME remoto se cartella locale assente)
MODEL_NAME = 'paraphrase-multilingual-MiniLM-L12-v2'
MODEL_LOCAL_DIR = resource_path(os.path.join("models", "paraphrase-multilingual-MiniLM-L12-v2"))
if os.path.exists(MODEL_LOCAL_DIR):
    MODEL_PATH = MODEL_LOCAL_DIR
    logging.info(f"Modello linguistico offline rilevato in: {MODEL_LOCAL_DIR}")
else:
    MODEL_PATH = None
    logging.error(f"Modello offline mancante in {MODEL_LOCAL_DIR}. Ricerca semantica disabilitata.")

# B.3 ensure_seed_data atomica: copia su .tmp, os.replace, e rollback in caso di errore
def ensure_seed_data():
    """Copia i dati seed in modo atomico da resource_path('seed_data') a data_dir() solo per i file assenti."""
    seed_dir = resource_path("seed_data")
    if not os.path.isdir(seed_dir):
        logging.warning(f"Cartella seed_data non trovata in {seed_dir}")
        return

    required_files = ["inapp_cache.db", "ada_index.faiss", "inapp_embeddings_ids.json"]
    newly_copied = []
    tmp_files = []

    try:
        for fname in required_files:
            dst = os.path.join(APP_DATA_DIR, fname)
            src = os.path.join(seed_dir, fname)
            if not os.path.exists(dst):
                if not os.path.exists(src):
                    raise FileNotFoundError(f"File seed sorgente mancante: {src}")
                tmp_dst = dst + ".tmp"
                tmp_files.append(tmp_dst)
                shutil.copy2(src, tmp_dst)
                os.replace(tmp_dst, dst)
                newly_copied.append(dst)
                tmp_files.remove(tmp_dst)
                logging.info(f"Dati seed copiati con successo: {fname} -> {dst}")

        # Copia atomica di atlante_extra.db se presente nel seed e assente in data_dir
        extra_fname = "atlante_extra.db"
        extra_dst = os.path.join(APP_DATA_DIR, extra_fname)
        extra_src = os.path.join(seed_dir, extra_fname)
        if not os.path.exists(extra_dst) and os.path.exists(extra_src):
            try:
                tmp_dst = extra_dst + ".tmp"
                shutil.copy2(extra_src, tmp_dst)
                os.replace(tmp_dst, extra_dst)
                logging.info(f"Dati seed opzionali copiati con successo: {extra_fname} -> {extra_dst}")
            except Exception as e_opt:
                logging.warning(f"Copia del seed opzionale {extra_fname} non riuscita: {e_opt}")
    except Exception as e:
        logging.error(f"Errore durante ensure_seed_data: {e}. Rollback dello stato parziale...")
        for tf in tmp_files:
            if os.path.exists(tf):
                try:
                    os.remove(tf)
                except Exception:
                    pass
        for cf in newly_copied:
            if os.path.exists(cf):
                try:
                    os.remove(cf)
                except Exception:
                    pass
        raise

# Garantisce la presenza atomica dei dati seed in data_dir() prima di qualsiasi lettura
ensure_seed_data()

torch = None
SentenceTransformer = None
HAS_SEMANTIC = None

def init_semantic_engine():
    """Inizializza torch e SentenceTransformer in modo resiliente."""
    global torch, SentenceTransformer, HAS_SEMANTIC
    if HAS_SEMANTIC is not None:
        return HAS_SEMANTIC
    if MODEL_PATH is None:
        HAS_SEMANTIC = False
        logging.warning("Ricerca semantica disattivata per assenza del modello locale.")
        return False
    try:
        import torch as _torch
        _torch.set_grad_enabled(False)
        if hasattr(_torch, 'set_num_threads'):
            _torch.set_num_threads(2)
        torch = _torch
        from sentence_transformers import SentenceTransformer as _SentenceTransformer
        SentenceTransformer = _SentenceTransformer
        HAS_SEMANTIC = True
        return True
    except (ImportError, OSError, Exception) as e:
        HAS_SEMANTIC = False
        torch = None
        SentenceTransformer = None
        logging.exception(f"Inizializzazione di torch/sentence_transformers fallita: {e}. Verrà usata solo la ricerca testuale e morfologica.")
        return False

def is_semantic_available() -> bool:
    """Restituisce True se il motore semantico (torch/SentenceTransformer + FAISS) è attivo e pronto."""
    return bool(HAS_SEMANTIC and embedder is not None and faiss_index is not None)

app = Flask(__name__, template_folder=resource_path("templates"))

# In-Memory Search Structures (Lightweight: Zero large text in RAM)
embedder = None
faiss_index = None       # Indice FAISS montato tramite Memory-Mapping (IO_FLAG_MMAP)
corpus_ada_ids = []      # ID ADA corrispondenti alle righe dell'indice FAISS
cp_titles = {}           # cp_code -> cp_title
cp_ada_mapping = {}      # cp_code -> [codice_ada]
ada_to_cps = {}          # codice_ada -> [cp_code]
cp_metadata = {}         # cp_code -> {title_lower, title_words, title_first_word, ada_titles_str, ada_words}
cp_codes_ordered = []
data_loaded = False

# Setup Worker State
setup_lock = threading.Lock()
setup_state = {
    "status": "idle",       # "idle", "running", "completed", "error"
    "progress": 0,          # 0 - 100
    "step_label": "Pronto",
    "logs": [],
    "error": None
}

@lru_cache(maxsize=200)
def get_query_embedding(query_text: str):
    """
    Genera l'embedding vettoriale della query utente strictly in CPU senza gradienti (torch.no_grad),
    con caching LRU (max 200). Evita ricalcoli e riduce drasticamente l'occupazione di RAM.
    """
    global embedder, HAS_SEMANTIC
    if not HAS_SEMANTIC or embedder is None:
        return None
    
    try:
        if torch is not None:
            with torch.no_grad():
                emb = embedder.encode([query_text], device="cpu", convert_to_tensor=False, show_progress_bar=False, normalize_embeddings=False)[0]
        else:
            emb = embedder.encode([query_text], device="cpu", convert_to_tensor=False, show_progress_bar=False, normalize_embeddings=False)[0]
        
        vec = np.array(emb, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(vec)
        return vec
    except Exception as e:
        logging.exception(f"Errore generazione embedding per la query '{query_text}': {e}. Ricerca semantica disattivata.")
        HAS_SEMANTIC = False
        embedder = None
        return None


ITALIAN_STOPWORDS = {
    'il', 'lo', 'la', 'i', 'gli', 'le', 'l',
    'un', 'uno', 'una',
    'di', 'a', 'da', 'in', 'con', 'su', 'per', 'tra', 'fra',
    'del', 'dello', 'della', 'dei', 'degli', 'delle',
    'al', 'allo', 'alla', 'ai', 'agli', 'alle',
    'dal', 'dallo', 'dalla', 'dai', 'dagli', 'dalle',
    'nel', 'nello', 'nella', 'nei', 'negli', 'nelle',
    'sul', 'sullo', 'sulla', 'sui', 'sugli', 'sulle',
    'e', 'ed', 'o', 'od', 'ma', 'se', 'che'
}

JOB_SYNONYMS = {
    'chef': {'cuoco', 'cuochi', 'cucina'},
    'cuoco': {'chef', 'cucina', 'cuochi'},
    'cuochi': {'chef', 'cucina', 'cuoco'},
    'cucina': {'cuoco', 'cuochi', 'chef', 'ristorazione'},
    'pizzaiolo': {'pizza', 'cuoco', 'cuochi'},
    'sviluppatore': {'programmatore', 'programmatori', 'software', 'developer'},
    'developer': {'programmatore', 'programmatori', 'software', 'sviluppatore'},
    'programmatore': {'sviluppatore', 'software', 'applicazioni'},
    'camionista': {'autista', 'autisti', 'camion', 'conduttori di mezzi pesanti'},
    'autotrasportatore': {'autista', 'autisti', 'camion'},
    'dottore': {'medico', 'medici', 'sanitario'},
    'chirurgo': {'chirurgiche', 'chirurgia', 'medico', 'medici'},
    'avvocato': {'legale', 'legali', 'giuridico'},
    'barista': {'barman', 'bar'},
    'barman': {'barista', 'baristi', 'bar'},
    'cameriere': {'sala', 'ristorazione'},
    'insegnante': {'docente', 'docenti', 'professore', 'professori', 'maestro', 'maestri'},
    'professore': {'docente', 'docenti', 'insegnante', 'insegnanti'},
    'docente': {'professore', 'professori', 'insegnante', 'insegnanti'},
    'muratore': {'edilizia', 'costruzioni'},
    'idraulico': {'termoidraulico', 'idraulica', 'tubazioni'},
    'elettricista': {'impianti elettrici', 'elettrici'},
    'falegname': {'legno', 'falegnameria'},
    'oss': {'operatore socio sanitario', 'socio-sanitario', 'socio-sanitari', 'sanitari', 'assistenza'},
    'socio': {'sociale', 'sociali', 'sociosanitario', 'socio-sanitario', 'socio-sanitari'},
    'sanitario': {'sanitari', 'sanitaria', 'sanitarie', 'salute', 'socio-sanitario', 'sociosanitario'},
    'sanitari': {'sanitario', 'sanitaria', 'sanitarie', 'salute', 'socio-sanitario', 'sociosanitari'},
    'sociale': {'sociali', 'socio', 'sociosanitario', 'socio-sanitario'},
    'sociali': {'sociale', 'socio', 'sociosanitario', 'socio-sanitari'},
    'infermiere': {'infermieri', 'sanitario', 'sanitari', 'assistenza'},
    'dentista': {'dentisti', 'odontoiatra', 'odontoiatri', 'odontotecnico', 'odontotecnici', 'dentale', 'dentali', 'odontoiatrico'},
    'dentisti': {'dentista', 'odontoiatra', 'odontoiatri', 'odontotecnico', 'odontotecnici', 'dentale', 'dentali', 'odontoiatrico'},
    'odontotecnico': {'odontotecnici', 'dentista', 'dentisti', 'protesi ortodontiche', 'dentale'},
    'odontotecnici': {'odontotecnico', 'dentista', 'dentisti', 'protesi ortodontiche', 'dentale'},
    'odontoiatra': {'odontoiatri', 'dentista', 'dentisti', 'dentale', 'odontoiatrico'},
    'odontoiatri': {'odontoiatra', 'dentista', 'dentisti', 'dentale', 'odontoiatrico'},
}

_italian_stemmer = snowballstemmer.stemmer('italian')

def stem_word(w: str) -> str:
    """Restituisce lo stem italiano della parola tramite snowballstemmer."""
    if not w:
        return ""
    return _italian_stemmer.stemWord(w.lower().strip())

def get_canonical_italian_form(w: str) -> str:
    """Restituisce la forma base/singolare canonica (es. cuochi -> cuoco, medici -> medico, camerieri -> cameriere)."""
    w = w.lower().strip()
    if len(w) < 3:
        return w
    if w.endswith('ieri') and len(w) >= 5:
        return w[:-4] + 'iere'
    if w.endswith('iere'):
        return w
    if w.endswith('isti') and len(w) >= 5:
        return w[:-4] + 'ista'
    if w.endswith('iste') and len(w) >= 5:
        return w[:-4] + 'ista'
    if w.endswith('ista'):
        return w
    if w.endswith('tori') and len(w) >= 5:
        return w[:-4] + 'tore'
    if w.endswith('trici') and len(w) >= 6:
        return w[:-5] + 'tore'
    if w.endswith('sori') and len(w) >= 5:
        return w[:-4] + 'sore'
    if w.endswith('chi') and len(w) >= 4:
        return w[:-3] + 'co'
    if w.endswith('che') and len(w) >= 4:
        return w[:-3] + 'co'
    if w.endswith('ghi') and len(w) >= 4:
        return w[:-3] + 'go'
    if w.endswith('ghe') and len(w) >= 4:
        return w[:-3] + 'go'
    if w.endswith('ci') and len(w) >= 4:
        return w[:-2] + 'co'
    if w.endswith('gi') and len(w) >= 4:
        return w[:-2] + 'go'
    if w.endswith('ie') and len(w) >= 4:
        return w[:-2] + 'ia'
    if w.endswith('i') and len(w) >= 3:
        return w[:-1] + 'o'
    return w

def get_italian_variants(word: str) -> set[str]:
    """Genera le varianti flessive italiane (singolare/plurale, maschile/femminile) con regole morfologiche e stemming."""
    w = word.lower().strip()
    if len(w) < 2:
        return {w}
    v = {w}

    if w in ('socio', 'sociale', 'sociali'):
        v.update({'socio', 'sociale', 'sociali', 'socio-sanitario', 'socio-sanitari', 'sociosanitario', 'sociosanitari'})
    if w in ('sanitario', 'sanitari', 'sanitaria', 'sanitarie'):
        v.update({'sanitario', 'sanitari', 'sanitaria', 'sanitarie', 'socio-sanitario', 'socio-sanitari'})
    if w in ('cuoco', 'cuochi', 'cuoca', 'cuoche'):
        v.update({'cuoco', 'cuochi', 'cuoca', 'cuoche', 'cucina'})
    if w in ('dentista', 'dentisti', 'dentiste'):
        v.update({'dentista', 'dentisti', 'dentiste', 'dentale', 'dentali'})
    if w in ('dentale', 'dentali'):
        v.update({'dentale', 'dentali', 'dentista', 'dentisti'})

    # -chi / -che <-> -co / -ca
    if w.endswith('chi') and len(w) >= 4:
        v.add(w[:-3] + 'co')
        v.add(w[:-3] + 'ca')
    elif w.endswith('co') and len(w) >= 3:
        v.add(w[:-2] + 'chi')
        v.add(w[:-2] + 'ci')
    elif w.endswith('ca') and len(w) >= 3:
        v.add(w[:-2] + 'che')
        v.add(w[:-2] + 'chi')

    if w.endswith('che') and len(w) >= 4:
        v.add(w[:-3] + 'ca')
        v.add(w[:-3] + 'co')

    # -ghi / -ghe <-> -go / -ga
    if w.endswith('ghi') and len(w) >= 4:
        v.add(w[:-3] + 'go')
        v.add(w[:-3] + 'ga')
    elif w.endswith('go') and len(w) >= 3:
        v.add(w[:-2] + 'ghi')
        v.add(w[:-2] + 'gi')
    elif w.endswith('ga') and len(w) >= 3:
        v.add(w[:-2] + 'ghe')
        v.add(w[:-2] + 'ghi')

    if w.endswith('ghe') and len(w) >= 4:
        v.add(w[:-3] + 'ga')
        v.add(w[:-3] + 'go')

    # -ci <-> -co, -ca, -ce
    if w.endswith('ci') and len(w) >= 4:
        v.add(w[:-2] + 'co')
        v.add(w[:-2] + 'ca')
        v.add(w[:-2] + 'ce')

    # -gi <-> -go, -ga, -ge
    if w.endswith('gi') and len(w) >= 4:
        v.add(w[:-2] + 'go')
        v.add(w[:-2] + 'ga')
        v.add(w[:-2] + 'ge')

    # -ie <-> -ia
    if w.endswith('ie') and len(w) >= 4:
        v.add(w[:-2] + 'ia')
    elif w.endswith('ia') and len(w) >= 4:
        v.add(w[:-2] + 'ie')

    # -ieri <-> -iere, -iera
    if w.endswith('ieri') and len(w) >= 5:
        v.add(w[:-4] + 'iere')
        v.add(w[:-4] + 'iera')
    elif w.endswith('iere') and len(w) >= 5:
        v.add(w[:-4] + 'ieri')
        v.add(w[:-4] + 'iera')

    # -isti / -iste <-> -ista
    if (w.endswith('isti') or w.endswith('iste')) and len(w) >= 5:
        v.add(w[:-4] + 'ista')
    elif w.endswith('ista') and len(w) >= 5:
        v.add(w[:-4] + 'isti')
        v.add(w[:-4] + 'iste')

    # -tori <-> -tore, -trice
    if w.endswith('tori') and len(w) >= 5:
        v.add(w[:-4] + 'tore')
        v.add(w[:-4] + 'trice')
    elif w.endswith('tore') and len(w) >= 5:
        v.add(w[:-4] + 'tori')
    elif w.endswith('trici') and len(w) >= 6:
        v.add(w[:-5] + 'tore')
        v.add(w[:-5] + 'trice')
    elif w.endswith('trice') and len(w) >= 6:
        v.add(w[:-5] + 'tori')
        v.add(w[:-5] + 'trici')

    # -sori <-> -sore
    if w.endswith('sori') and len(w) >= 5:
        v.add(w[:-4] + 'sore')
    elif w.endswith('sore') and len(w) >= 5:
        v.add(w[:-4] + 'sori')

    # -aio <-> -ai
    if w.endswith('aio') and len(w) >= 4:
        v.add(w[:-3] + 'ai')
    elif w.endswith('ai') and len(w) >= 3:
        v.add(w[:-2] + 'aio')

    # Desinenze regolari
    if w.endswith('i') and len(w) >= 3:
        v.add(w[:-1] + 'o')
        v.add(w[:-1] + 'e')
        v.add(w[:-1] + 'a')
    elif w.endswith('e') and len(w) >= 3:
        v.add(w[:-1] + 'a')
        v.add(w[:-1] + 'i')
        v.add(w[:-1] + 'o')
    elif w.endswith('o') and len(w) >= 3:
        v.add(w[:-1] + 'i')
        v.add(w[:-1] + 'a')
    elif w.endswith('a') and len(w) >= 3:
        v.add(w[:-1] + 'e')
        v.add(w[:-1] + 'i')

    return v

get_grammatical_inflections = get_italian_variants

def is_setup_completed():
    """Controlla se il database locale SQLite e l'indice FAISS esistono e sono pronti."""
    if not os.path.exists(DB_PATH) or not os.path.exists(FAISS_INDEX_FILE) or not os.path.exists(EMBEDDINGS_IDS_FILE):
        return False
    try:
        with closing(sqlite3.connect(DB_PATH)) as conn:
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='adas'")
            if not cur.fetchone():
                return False
            cur.execute("SELECT COUNT(*) FROM adas")
            count = cur.fetchone()[0]
            return count > 0
    except Exception:
        logging.exception("Verifica stato di completamento setup fallita")
        return False

def add_setup_log(msg):
    timestamp = time.strftime("%H:%M:%S")
    with setup_lock:
        setup_state["logs"].append(f"[{timestamp}] {msg}")
    print(f"[SETUP {timestamp}] {msg}")

def set_setup_state(status=None, progress=None, step_label=None, error=None):
    with setup_lock:
        if status is not None:
            setup_state["status"] = status
        if progress is not None:
            setup_state["progress"] = progress
        if step_label is not None:
            setup_state["step_label"] = step_label
        if error is not None:
            setup_state["error"] = error

def extract_and_save_ada_item(cur, item):
    """
    Estrae i dati gestendo i campi mancanti tramite .get('campo', '') e calcola il
    testo_semantico strutturato secondo Task 4:
    'Professione: {titolo}. Settore: {sep}. Attività: {processi} {descrizione}'.
    """
    codice_ada = str(item.get('codice_ada', '')).strip()
    titolo_ada = str(item.get('titolo_ada', '')).strip()
    if not codice_ada:
        return None

    settore_obj = item.get('settore', '')
    if isinstance(settore_obj, dict):
        settore_tit = str(settore_obj.get('titolo_settore', '')).strip()
    else:
        settore_tit = str(settore_obj or '').strip()

    proc_obj = item.get('processo_produttivo', '')
    if isinstance(proc_obj, dict):
        proc_tit = str(proc_obj.get('titolo_processo_produttivo', '')).strip()
    else:
        proc_tit = str(proc_obj or '').strip()

    seq_obj = item.get('sequenza', '')
    if isinstance(seq_obj, dict):
        seq_tit = str(seq_obj.get('titolo_sequenza', '')).strip()
    else:
        seq_tit = str(seq_obj or '').strip()

    descrizione = f"Settore {settore_tit}, {seq_tit}".strip()

    competenze_list = []
    risultati_list = []

    ra_raw = item.get('risultati_attesi', [])
    if isinstance(ra_raw, list):
        for ra in ra_raw:
            if isinstance(ra, dict):
                r_tit = str(ra.get('titolo_risultato', '')).strip()
                if r_tit:
                    risultati_list.append(r_tit)
                att_list = ra.get('attivita', [])
                if isinstance(att_list, list):
                    for att in att_list:
                        if isinstance(att, dict):
                            a_tit = str(att.get('titolo_attivita', '')).strip()
                            if a_tit and a_tit not in competenze_list:
                                competenze_list.append(a_tit)

    if not competenze_list and 'attivita_fallback' in item:
        competenze_list = [str(x).strip() for x in item.get('attivita_fallback', []) if str(x).strip()]

    codici_cp_raw = item.get('codici_cp', [])
    codici_cp_clean = []
    if isinstance(codici_cp_raw, list):
        for cp in codici_cp_raw:
            if isinstance(cp, dict):
                c_code = str(cp.get('codice_cp', '')).strip().replace('.0', '')
                c_title = str(cp.get('titolo_cp', '')).strip()
                if c_code:
                    codici_cp_clean.append({"codice_cp": c_code, "titolo_cp": c_title})

    # Task 4: Ingegneria del testo semantico (Information Retrieval):
    # "Professione: {titolo}. Settore: {sep}. Attività: {processi} {descrizione}"
    cp_titles_list = [str(cp.get('titolo_cp', '')).strip() for cp in codici_cp_clean if cp.get('titolo_cp')]
    cp_titles_str = ", ".join(cp_titles_list)
    titolo_contesto = f"{cp_titles_str} - {titolo_ada}" if cp_titles_str else titolo_ada
    sep_val = settore_tit if settore_tit else "Generale"
    proc_val = f"{proc_tit} {seq_tit}".strip()
    desc_val = ", ".join(competenze_list[:15]) if competenze_list else (descrizione or "")

    testo_semantico = f"Professione: {titolo_contesto}. Settore: {sep_val}. Attività: {proc_val} {desc_val}".strip()

    cur.execute("""
    INSERT OR REPLACE INTO adas (
        codice_ada, titolo_ada, descrizione, settore, processo, sequenza,
        competenze, risultati_attesi, codici_cp, testo_semantico
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        codice_ada, titolo_ada, descrizione, settore_tit, proc_tit, seq_tit,
        json.dumps(competenze_list, ensure_ascii=False),
        json.dumps(risultati_list, ensure_ascii=False),
        json.dumps(codici_cp_clean, ensure_ascii=False),
        testo_semantico
    ))

    return codice_ada

def ingest_local_backup_stream(cur, conn):
    """Fallback di sicurezza: legge i file locali Excel ed esegue l'ingestione in SQLite a piccoli batch con commit immediati."""
    import pandas as pd
    file_ada = os.path.join(API_DIR, "2026-02-17_ADA_completo.xlsx")
    file_cp = os.path.join(API_DIR, "2026-02-17_ADA_cp2021_completo.xlsx")
    file_att = os.path.join(API_DIR, "2026-02-17_attivita_ada_completo.xlsx")
    file_ris = os.path.join(API_DIR, "2026-02-17_risultati_attesi_completo.xlsx")
    file_sep = os.path.join(API_DIR, "2026-02-17_cp2021_sep_completo.xlsx")

    if not os.path.exists(file_ada):
        return 0

    df_ada = pd.read_excel(file_ada)
    df_cp = pd.read_excel(file_cp) if os.path.exists(file_cp) else None
    df_att = pd.read_excel(file_att) if os.path.exists(file_att) else None
    df_ris = pd.read_excel(file_ris) if os.path.exists(file_ris) else None

    att_map = {}
    if df_att is not None and 'codice ADA' in df_att.columns:
        df_att['codice ADA'] = df_att['codice ADA'].astype(str).str.strip()
        att_map = df_att.groupby('codice ADA')['attività'].apply(lambda s: [str(x) for x in s.dropna()]).to_dict()

    ris_map = {}
    if df_ris is not None and 'AdA' in df_ris.columns:
        df_ris['AdA'] = df_ris['AdA'].astype(str).str.strip()
        ris_map = df_ris.groupby('AdA')['Titolo'].apply(lambda s: [str(x) for x in s.dropna()]).to_dict()

    cp_map = {}
    if df_cp is not None and 'Codice ADA' in df_cp.columns:
        df_cp['Codice ADA'] = df_cp['Codice ADA'].astype(str).str.strip()
        for _, r in df_cp.iterrows():
            ada_c = str(r['Codice ADA']).strip()
            cp_c = str(r.get('Codice CP', '')).strip().replace('.0', '')
            cp_t = str(r.get('Titolo CP', '')).strip()
            if ada_c not in cp_map:
                cp_map[ada_c] = []
            if cp_c and not any(x['codice_cp'] == cp_c for x in cp_map[ada_c]):
                cp_map[ada_c].append({'codice_cp': cp_c, 'titolo_cp': cp_t})

    total = 0
    for idx, (_, r) in enumerate(df_ada.iterrows(), 1):
        cod = str(r.get('Codice ADA', '')).strip()
        tit = str(r.get('Titolo ADA', '')).strip()
        if not cod:
            continue
        item = {
            "codice_ada": cod,
            "titolo_ada": tit,
            "settore": {"titolo_settore": str(r.get('SEP', 'N/D'))},
            "processo_produttivo": {"titolo_processo_produttivo": str(r.get('Processo', 'N/D'))},
            "sequenza": {"titolo_sequenza": str(r.get('Sequenza', 'N/D'))},
            "risultati_attesi": [{"titolo_risultato": x, "attivita": []} for x in ris_map.get(cod, [])],
            "attivita_fallback": att_map.get(cod, []),
            "codici_cp": cp_map.get(cod, [])
        }
        extract_and_save_ada_item(cur, item)
        total += 1
        if total % 50 == 0:
            conn.commit()
            gc.collect()

    conn.commit()
    return total

def strip_bom_from_file(file_path):
    """
    Rimuove il Byte Order Mark (BOM - \ufeff / b'\xef\xbb\xbf') all'inizio del file
    scaricato prima del parsing, leggendo e riscrivendo a chunk per preservare la RAM.
    """
    try:
        if not os.path.exists(file_path) or os.path.getsize(file_path) < 3:
            return False
        with open(file_path, 'rb') as f:
            header = f.read(3)
        if header == b'\xef\xbb\xbf':
            temp_clean = file_path + ".clean"
            with open(file_path, 'rb') as f_in, open(temp_clean, 'wb') as f_out:
                f_in.seek(3)
                while chunk := f_in.read(65536):
                    f_out.write(chunk)
            os.replace(temp_clean, file_path)
            return True
    except Exception as e:
        logging.exception(f"Avviso rimozione BOM dal file {file_path}")
    return False

def stream_download_and_ingest():
    """
    Task 3: Ingestione dati in streaming (prevenzione OOM).
    Scarica e processa pagina per pagina in SQLite eseguendo commit immediati e
    svuotando la memoria per non eccedere il limite rigoroso di RAM.
    """
    temp_json_path = TEMP_STREAM_FILE
    url = f"{INAPP_API_BASE}/adaCompleto"
    add_setup_log(f"Avvio download streaming dall'API INAPP: {url}...")

    download_success = False

    # 1. Download in streaming su file temporaneo tramite curl (0 MB di RAM allocata in Python)
    try:
        creationflags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0
        cmd = ["curl.exe", "-s", "-L", "--compressed", "-o", temp_json_path, url]
        res = subprocess.run(cmd, capture_output=True, timeout=90, creationflags=creationflags)
        if res.returncode == 0 and os.path.exists(temp_json_path) and os.path.getsize(temp_json_path) > 1000:
            download_success = True
            add_setup_log(f"Download streaming completato con successo su file temporaneo ({os.path.getsize(temp_json_path)/1024:.1f} KB).")
    except Exception as e:
        logging.exception("Tentativo download via curl fallito")
        add_setup_log(f"[WARN] Tentativo download via curl: {e}")

    # 2. Download alternativo con httpx in streaming a chunk da 64KB
    if not download_success:
        try:
            import httpx
            with httpx.stream("GET", url, headers={'User-Agent': 'curl/8.4.0'}, timeout=60.0, follow_redirects=True) as r:
                if r.status_code == 200:
                    with open(temp_json_path, 'wb') as f_out:
                        for chunk in r.iter_bytes(chunk_size=65536):
                            f_out.write(chunk)
                    download_success = True
                    add_setup_log("Download streaming alternativo completato tramite httpx.")
        except Exception as e:
            logging.exception("Tentativo streaming httpx fallito")
            add_setup_log(f"[WARN] Tentativo streaming httpx: {e}")

    # Ingestione pagina per pagina in SQLite con context manager closing e transaction
    PAGE_SIZE = 50
    total_saved = 0

    with closing(sqlite3.connect(DB_PATH)) as conn:
        with conn:  # Gestisce commit/rollback automatico
            cur = conn.cursor()
            if download_success and os.path.exists(temp_json_path):
                try:
                    # FIX DECODIFICA BOM: rimuove il BOM UTF-8 iniziale se presente
                    if strip_bom_from_file(temp_json_path):
                        add_setup_log("Rilevato e rimosso Byte Order Mark (BOM) UTF-8 all'inizio del file JSON.")

                    add_setup_log("Ingestione pagina per pagina (batch da 50 record) con scrittura immediata in SQLite...")
                    page_items = []
                    page_idx = 1

                    # Apre forzando la codifica utf-8-sig per gestire in modo trasparente e in streaming qualsiasi BOM
                    with open(temp_json_path, 'r', encoding='utf-8-sig') as f_json:
                        for item in ijson.items(f_json, 'result.item'):
                            page_items.append(item)
                            if len(page_items) >= PAGE_SIZE:
                                for itm in page_items:
                                    extract_and_save_ada_item(cur, itm)
                                conn.commit()  # Scrive IMMEDIATAMENTE su disco
                                total_saved += len(page_items)
                                del page_items[:]  # Pulisce la lista dalla memoria
                                gc.collect()       # Libera la RAM
                                add_setup_log(f"Salvata pagina {page_idx} ({total_saved} ADA in cache)...")
                                page_idx += 1

                        if page_items:
                            for itm in page_items:
                                extract_and_save_ada_item(cur, itm)
                            conn.commit()
                            total_saved += len(page_items)
                            del page_items[:]
                            gc.collect()

                    add_setup_log(f"Ingestione streaming completata: {total_saved} record salvati in SQLite.")
                finally:
                    if os.path.exists(temp_json_path):
                        try:
                            os.remove(temp_json_path)
                        except Exception:
                            logging.exception("Impossibile rimuovere il file temporaneo JSON")
            else:
                add_setup_log("[WARN] Connessione remota non disponibile. Ingestione streaming dai file locali di backup...")
                total_saved = ingest_local_backup_stream(cur, conn)
                add_setup_log(f"Ingestione da backup locale completata: {total_saved} record salvati.")

    return total_saved

def init_sqlite_db():
    """Inizializza lo schema del database SQLite locale e la vista ada_data per query mirate."""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        with conn:  # Gestisce commit/rollback automatico
            cur = conn.cursor()
            cur.execute("""
            CREATE TABLE IF NOT EXISTS adas (
                codice_ada TEXT PRIMARY KEY,
                titolo_ada TEXT,
                descrizione TEXT,
                settore TEXT,
                processo TEXT,
                sequenza TEXT,
                competenze TEXT,
                risultati_attesi TEXT,
                codici_cp TEXT,
                testo_semantico TEXT
            )
            """)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS setup_meta (
                key TEXT PRIMARY KEY,
                value TEXT
            )
            """)
            cur.execute("""
            CREATE VIEW IF NOT EXISTS ada_data AS
            SELECT codice_ada AS id, * FROM adas
            """)

def run_setup_worker():
    """Worker di background che esegue sincronizzazione streaming, database e calcolo vettoriale FAISS."""
    global embedder, faiss_index, corpus_ada_ids, data_loaded
    try:
        set_setup_state(status="running", progress=5, step_label="Scaricamento archivio ufficiale...")
        add_setup_log(f"Avvio procedura di configurazione per {APP_NAME}...")
        
        # Inizializza DB SQLite
        init_sqlite_db()
        add_setup_log("Database locale inapp_cache.db inizializzato.")

        # Fase 1: Ingestione streaming dati (Task 3)
        total_saved = stream_download_and_ingest()
        set_setup_state(progress=35, step_label=f"Salvate {total_saved} professioni. Preparazione ricerca...")

        # Fase 2: Caricamento modello SentenceTransformer strictly in CPU (Task 2)
        init_semantic_engine()
        if HAS_SEMANTIC:
            add_setup_log(f"Caricamento modello linguistico su CPU ({MODEL_PATH})...")
            embedder = SentenceTransformer(MODEL_PATH, device="cpu")
            embedder.eval()  # Modalità di valutazione
            if torch is not None:
                torch.set_grad_enabled(False)
            add_setup_log("Modello AI pronto per l'elaborazione.")

            # Fase 3: Batching vettoriale e salvataggio incrementale FAISS (Task 5)
            batch_size = 64
            ada_ids_ordered = []
            idx_faiss = None

            with closing(sqlite3.connect(DB_PATH)) as conn:
                cur = conn.cursor()
                cur.execute("SELECT COUNT(*) FROM adas")
                total_items = cur.fetchone()[0]
                total_batches = (total_items + batch_size - 1) // batch_size
                add_setup_log(f"Elaborazione semantica ({total_batches} blocchi da {batch_size} elementi)...")

                for b_idx in range(total_batches):
                    offset = b_idx * batch_size
                    cur.execute("""
                        SELECT codice_ada, testo_semantico 
                        FROM adas 
                        ORDER BY codice_ada 
                        LIMIT ? OFFSET ?
                    """, (batch_size, offset))
                    rows = cur.fetchall()
                    if not rows:
                        break

                    batch_ids = [r[0] for r in rows]
                    batch_texts = [r[1] for r in rows]

                    # Inferenza strictly su CPU senza gradienti
                    if torch is not None:
                        with torch.no_grad():
                            batch_embs = embedder.encode(
                                batch_texts, device="cpu", convert_to_tensor=False,
                                show_progress_bar=False, normalize_embeddings=False
                            )
                    else:
                        batch_embs = embedder.encode(
                            batch_texts, device="cpu", convert_to_tensor=False,
                            show_progress_bar=False, normalize_embeddings=False
                        )

                    batch_mat = np.array(batch_embs, dtype=np.float32)
                    faiss.normalize_L2(batch_mat)

                    if idx_faiss is None:
                        dim = batch_mat.shape[1]
                        idx_faiss = faiss.IndexFlatIP(dim)

                    idx_faiss.add(batch_mat)
                    ada_ids_ordered.extend(batch_ids)

                    progress_val = int(35 + ((b_idx + 1) / total_batches) * 58)
                    set_setup_state(
                        progress=progress_val,
                        step_label=f"Ottimizzazione ricerca intelligente: {len(ada_ids_ordered)} su {total_items} elementi..."
                    )
                    add_setup_log(f"Completato blocco {b_idx + 1}/{total_batches}: elaborate {len(ada_ids_ordered)}/{total_items} professioni.")

                    del rows, batch_ids, batch_texts, batch_embs, batch_mat
                    gc.collect()

            # Task 5: Salva l'indice FAISS generato su disco come ada_index.faiss
            add_setup_log(f"Salvataggio indice di ricerca su disco ({FAISS_INDEX_FILE})...")
            faiss.write_index(idx_faiss, FAISS_INDEX_FILE)

            with open(EMBEDDINGS_IDS_FILE, 'w', encoding='utf-8') as f:
                json.dump(ada_ids_ordered, f)

            del idx_faiss
            gc.collect()

            add_setup_log(f"Indice di ricerca pronto per l'utilizzo offline.")
        else:
            add_setup_log("[WARN] sentence-transformers non disponibile, la ricerca semantica utilizzerà fallback testuale.")

        # Fase 4: Registrazione metadato completamento in SQLite
        with closing(sqlite3.connect(DB_PATH)) as conn:
            with conn:  # Gestisce commit/rollback automatico
                cur = conn.cursor()
                cur.execute("INSERT OR REPLACE INTO setup_meta (key, value) VALUES ('setup_completed', 'true')")
                cur.execute("INSERT OR REPLACE INTO setup_meta (key, value) VALUES ('completed_at', ?)", (time.strftime("%Y-%m-%d %H:%M:%S"),))

        # Fase 5: Caricamento strutture in memoria (Lightweight mmap)
        set_setup_state(progress=98, step_label="Finalizzazione archivio locale...")
        load_from_sqlite()

        set_setup_state(status="completed", progress=100, step_label="Configurazione completata con successo!")
        add_setup_log(f"[SUCCESS] Configurazione completata! {APP_NAME} è pronta per l'uso offline.")

    except Exception as e:
        logging.exception("Errore critico durante l'esecuzione del setup worker")
        err_msg = str(e)
        set_setup_state(status="error", error=err_msg, step_label="Errore durante l'inizializzazione")
        add_setup_log(f"[ERROR] Processo interrotto per errore: {err_msg}")

def load_from_sqlite():
    """
    Carica i dati in modalità ad altissima efficienza di RAM:
    - Metadati leggeri in RAM (solo codici CP, titoli e mapping ADA).
    - ZERO testi completi (descrizioni, competenze, risultati attesi) residenti in memoria Python.
    - Indice FAISS caricato tramite Memory Mapping (IO_FLAG_MMAP), leggendo i vettori direttamente da disco.
    """
    global cp_titles, cp_ada_mapping, ada_to_cps, cp_metadata, cp_codes_ordered
    global faiss_index, corpus_ada_ids, embedder, data_loaded, HAS_SEMANTIC

    if not is_setup_completed():
        return False

    print("Caricamento metadati essenziali dal database SQLite locale (inapp_cache.db)...")
    with closing(sqlite3.connect(DB_PATH)) as conn:
        with conn:
            cur = conn.cursor()
            # Assicura la presenza della vista ada_data
            cur.execute("""
            CREATE VIEW IF NOT EXISTS ada_data AS
            SELECT codice_ada AS id, * FROM adas
            """)
        # Estrazione mirata e leggera: SOLO codice ADA, titolo ADA, settore e codici CP associati
        # I testi pesanti (competenze, risultati, descrizioni) NON vengono caricati in RAM
        cur.execute("SELECT codice_ada, titolo_ada, settore, codici_cp FROM adas")
        rows = cur.fetchall()

    cp_titles.clear()
    cp_ada_mapping.clear()
    ada_to_cps.clear()
    cp_metadata.clear()
    ada_titles_map = {}
    ada_sectors_map = {}

    for row in rows:
        codice_ada, titolo_ada, settore_ada, cp_json = row
        ada_titles_map[codice_ada] = titolo_ada or ""
        ada_sectors_map[codice_ada] = (settore_ada or "").lower()
        codici_cp = json.loads(cp_json) if cp_json else []

        for cp in codici_cp:
            cp_code = cp.get("codice_cp", "").strip()
            cp_title = cp.get("titolo_cp", "").strip()
            if not cp_code:
                continue

            if cp_code not in cp_titles:
                cp_titles[cp_code] = cp_title
                cp_ada_mapping[cp_code] = []

            if codice_ada not in cp_ada_mapping[cp_code]:
                cp_ada_mapping[cp_code].append(codice_ada)

            if codice_ada not in ada_to_cps:
                ada_to_cps[codice_ada] = []
            if cp_code not in ada_to_cps[codice_ada]:
                ada_to_cps[codice_ada].append(cp_code)

    # Costruisci metadati di ricerca leggeri (solo parole per keyword matching)
    for cp_code, cp_title in cp_titles.items():
        title_words = [w.lower() for w in re.findall(r'\b\w+\b', cp_title)]
        title_stems = set(stem_word(w) for w in title_words if len(w) >= 3)
        first_word = title_words[0] if title_words else ""
        first_stem = stem_word(first_word) if first_word else ""
        associated_ada_codes = cp_ada_mapping.get(cp_code, [])
        ada_titles = [ada_titles_map.get(ac, "") for ac in associated_ada_codes]
        ada_str = " ".join(ada_titles).lower()
        ada_words = set(re.findall(r'\b\w+\b', ada_str))
        sectors_str = " ".join(ada_sectors_map.get(ac, "") for ac in associated_ada_codes)
        sectors_words = set(re.findall(r'\b\w+\b', sectors_str))

        cp_metadata[cp_code] = {
            "cp_code": cp_code,
            "title": cp_title,
            "title_lower": cp_title.lower(),
            "title_words": title_words,
            "title_stems": title_stems,
            "title_first_word": first_word,
            "title_first_stem": first_stem,
            "ada_titles_str": ada_str,
            "ada_words": ada_words,
            "sectors_words": sectors_words
        }

    cp_codes_ordered = list(cp_titles.keys())
    print(f"Indice pronto: {len(cp_codes_ordered)} professioni CP e {len(ada_titles_map)} ADA indicizzate.")

    # 2. INTEGRAZIONE FAISS CON MEMORY MAPPING (mmap):
    # NON carica l'indice in RAM. Usa faiss.read_index(..., faiss.IO_FLAG_MMAP)
    init_semantic_engine()
    if HAS_SEMANTIC and os.path.exists(FAISS_INDEX_FILE):
        try:
            print(f"Collegamento memory-mapped ad indice FAISS ({FAISS_INDEX_FILE})...")
            faiss_index = faiss.read_index(FAISS_INDEX_FILE, faiss.IO_FLAG_MMAP)
            
            if os.path.exists(EMBEDDINGS_IDS_FILE):
                with open(EMBEDDINGS_IDS_FILE, 'r', encoding='utf-8') as f:
                    corpus_ada_ids = json.load(f)

            if embedder is None and SentenceTransformer is not None:
                print(f"Inizializzazione embedder locale su CPU ({MODEL_PATH})...")
                embedder = SentenceTransformer(MODEL_PATH, device="cpu")
                embedder.eval()
                if torch is not None:
                    torch.set_grad_enabled(False)
            print(f"Indice FAISS mmap pronto ({faiss_index.ntotal} vettori letti direttamente da disco)!")
        except Exception as e:
            HAS_SEMANTIC = False
            embedder = None
            faiss_index = None
            logging.exception(f"Errore caricamento modello semantico o indice FAISS mmap: {e}. Ricerca semantica disabilitata.")

    data_loaded = True
    return True

# -------------------------------------------------------------
# MIDDLEWARE DI SETUP & ROTTE WEB
# -------------------------------------------------------------

@app.before_request
def check_setup():
    """Reindirizza l'utente a /setup al primo avvio se il DB o gli embeddings non esistono."""
    path = request.path
    if path.startswith('/setup') or path.startswith('/api/setup') or path.startswith('/static'):
        return None

    if not is_setup_completed():
        return redirect('/setup')

@app.route('/setup')
def setup_page():
    return render_template('setup.html')

@app.route('/api/setup/start', methods=['POST'])
def start_setup():
    with setup_lock:
        if setup_state["status"] == "running":
            return jsonify({"status": "running", "message": "Inizializzazione già in corso."})
        setup_state["status"] = "running"
        setup_state["progress"] = 0
        setup_state["logs"] = []
        setup_state["error"] = None
        setup_state["step_label"] = "Avvio processo..."

    worker_thread = threading.Thread(target=run_setup_worker, daemon=True)
    worker_thread.start()
    return jsonify({"status": "started", "message": "Setup avviato con successo."})

@app.route('/api/setup/status', methods=['GET'])
def get_setup_status():
    with setup_lock:
        return jsonify(setup_state)

@app.route('/api/sync-inapp', methods=['POST'])
def sync_inapp():
    """Endpoint per avviare la risincronizzazione del database locale INAPP."""
    return start_setup()

@app.route('/')
def index():
    return render_template('index.html', shutdown_token=SHUTDOWN_TOKEN, semantic=is_semantic_available())

@app.route('/health', methods=['GET'])
def health():
    """Endpoint di stato per il rilevamento di singola istanza e disponibilità ricerca semantica."""
    return jsonify({"status": "ok", "app": APP_NAME, "semantic": is_semantic_available()})

@app.route('/shutdown', methods=['POST'])
def shutdown():
    """Endpoint protetto per lo spegnimento controllato del server locale."""
    # Accetta solo richieste da 127.0.0.1 / localhost
    remote_ip = request.remote_addr
    if remote_ip not in ("127.0.0.1", "localhost", "::1"):
        logging.warning(f"Tentativo di spegnimento non autorizzato da IP remoto: {remote_ip}")
        return jsonify({"error": "Forbidden"}), 403

    data = request.get_json(silent=True) or {}
    token = data.get("token")
    if not token or not secrets.compare_digest(str(token), SHUTDOWN_TOKEN):
        logging.warning("Tentativo di spegnimento con token non valido o assente.")
        return jsonify({"error": "Unauthorized"}), 401

    logging.info("Richiesta di spegnimento autorizzata ricevuta. Chiusura in corso...")

    # Rimuovi file della porta e lock se presenti
    for fpath in (PORT_FILE, LOCK_FILE):
        try:
            if os.path.exists(fpath):
                os.remove(fpath)
        except Exception:
            pass

    # Flush dei file di log
    for handler in logging.getLogger().handlers:
        try:
            handler.flush()
        except Exception:
            pass

    def _terminate():
        time.sleep(0.3)
        os._exit(0)

    threading.Thread(target=_terminate, daemon=True).start()
    return jsonify({"status": "shutdown", "message": f"{APP_NAME} chiusa, puoi chiudere questa scheda."})

@app.route('/api/professioni', methods=['GET'])
def get_professioni():
    """
    Motore di Ricerca Ibrida (Hybrid Search: Lexical + Semantic):
    1. Ricerca Lessicale Esatta (SQLite + In-Memory CP index):
       - Estrae corrispondenze certe (titoli CP, codici CP, titoli ADA, processi, sequenze).
       - Verifica con word-boundary regex per evitare falsi positivi da sottostringhe (es. 'denti' in 'dipendenti').
       - In cima assoluta alla lista dei risultati.
    2. Sbarramento Rigoroso FAISS (Semantic Search Thresholding):
       - Esclude categoricamente i vettori sotto la soglia di pertinenza (sim < 0.55 su Cosine Similarity o L2 > 1.1).
       - Nessun riempimento forzato a 25: restituisce solo i record che superano la soglia.
    3. Ricalibratura e Merge Finale:
       - Lexical in cima, seguiti da Semantic ordinati per score/similarità decrescente.
       - Log dettagliati in console con score e provenienza ('lexical' o 'semantic').
    4. Estrema Ottimizzazione SQL (Lazy Extraction):
       - Estrae testi completi solo per i record finali deduplicati.
    """
    print(f"\n--> RICEVUTA RICHIESTA API: {request.url}")
    if not data_loaded:
        load_from_sqlite()

    if not cp_titles:
        return jsonify({"error": "Il database locale non è stato inizializzato. Vai a /setup."}), 500

    q = request.args.get('q', '').strip()
    print(f"--> QUERY CERCATA: '{q}'")
    if not q or len(q) <= 2:
        return jsonify([])

    q_clean = q.lower().strip()
    # Supporta sia "5.2.2.1" che codici con trailing .0 come "5.2.2.1.0"
    q_code = q_clean.rstrip('.0') if (q_clean.replace('.', '').isdigit() and q_clean.endswith('.0')) else q_clean

    raw_tokens = re.findall(r'\b\w+\b', q_clean)
    tokens = [t for t in raw_tokens if t not in ITALIAN_STOPWORDS and len(t) >= 2]
    if not tokens:
        tokens = raw_tokens if raw_tokens else [q_clean]

    # Distinzione tra ruoli generici e sostantivi qualificanti
    GENERIC_ROLES = {
        'operatore', 'operatori', 'operatrice', 'operatrici',
        'tecnico', 'tecnici', 'tecnica', 'tecniche',
        'addetto', 'addetti', 'addetta', 'addette',
        'specialista', 'specialisti', 'esperto', 'esperti', 'esperta', 'esperte',
        'assistente', 'assistenti', 'responsabile', 'responsabili',
        'agente', 'agenti', 'personale', 'professioni',
        'conduttore', 'conduttori', 'conduttrice', 'conduttrici',
        'lavoratore', 'lavoratori', 'lavoratrice', 'lavoratrici',
        'manovale', 'manovali', 'aiuto', 'figura', 'figure',
        'operaio', 'operai', 'operaia', 'operaie',
        'impiegato', 'impiegati', 'incaricato', 'incaricati'
    }

    substantive_tokens = [t for t in tokens if t not in GENERIC_ROLES]
    if not substantive_tokens:
        substantive_tokens = list(tokens)

    # =========================================================================
    # FASE 1: RICERCA LESSICALE TESTUALE ESATTA E NORMALIZZATA (SQLite + CP Titles)
    # =========================================================================
    query_variants = set()
    canonical_tokens = []
    token_stems = set()

    for t in substantive_tokens:
        canon = get_canonical_italian_form(t)
        canonical_tokens.append(canon)
        token_stems.add(stem_word(t))
        token_stems.add(stem_word(canon))

        t_vars = get_italian_variants(t)
        t_vars.add(canon)
        t_vars.update(get_italian_variants(canon))
        query_variants.update(t_vars)
        for tv in t_vars:
            token_stems.add(stem_word(tv))

        # Recupera sinonimi per il termine, la forma canonica e le varianti
        syns_to_add = set()
        for v in t_vars:
            syns = JOB_SYNONYMS.get(v, set())
            syns_to_add.update(syns)

        for s in syns_to_add:
            if s in ('assistenza', 'sala'):
                continue
            query_variants.add(s)
            query_variants.update(get_italian_variants(s))

    canonical_q_clean = " ".join(canonical_tokens) if canonical_tokens else q_clean

    clean_terms = [q_clean]
    clean_terms.extend(list(tokens))
    clean_terms.extend(list(query_variants))
    clean_terms = list(dict.fromkeys([t.strip().lower() for t in clean_terms if len(t.strip()) >= 3 and t.strip().lower() not in ITALIAN_STOPWORDS]))

    lexical_cp_scores = {}  # cp_code -> {"score": int, "origin": "lexical", "details": str}

    # Varianti per match iniziale del titolo
    title_start_variants = set()
    title_start_variants.add(q_clean)
    for t in substantive_tokens:
        title_start_variants.update(get_italian_variants(t))

    # 1.1 Match diretto in memoria su codici e titoli CP (O(1) / O(N) leggero)
    for cp_code, cp_title in cp_titles.items():
        t_low = cp_title.lower()
        meta = cp_metadata.get(cp_code, {})

        # Priorità 1: Match esatto codice CP (es. "3.2.1.6.2" o "5.2.2.1.0")
        if q_clean == cp_code.lower() or q_code == cp_code.lower():
            lexical_cp_scores[cp_code] = {"score": 2500, "origin": "lexical", "details": f"Codice esatto CP {cp_code}"}
        # Priorità 2: Match esatto frase/inizio titolo CP con forma originale (es. "cuochi" -> "Cuochi in...")
        elif q_clean == t_low or t_low.startswith(q_clean + " "):
            lexical_cp_scores[cp_code] = {"score": 2200, "origin": "lexical", "details": f"Match esatto frase nel titolo CP: '{cp_title}'"}
        # Priorità 3: Match variante normalizzata in testa al titolo CP (es. "cuoco" -> "Cuochi in...", "camerieri" -> "Camerieri di...")
        elif any(t_low == v or t_low.startswith(v + " ") for v in title_start_variants if len(v) >= 4):
            matched_v = next(v for v in title_start_variants if len(v) >= 4 and (t_low == v or t_low.startswith(v + " ")))
            lexical_cp_scores[cp_code] = {"score": 2100, "origin": "lexical", "details": f"Match variante normalizzata '{matched_v}' in testa al titolo CP: '{cp_title}'"}
        # Priorità 4: Sottostringa query originale nel titolo CP
        elif q_clean in t_low and len(q_clean) >= 4:
            lexical_cp_scores[cp_code] = {"score": 1800, "origin": "lexical", "details": f"Sottostringa query nel titolo CP: '{cp_title}'"}
        else:
            # Match con word-boundary per termini e varianti
            matched_subs_in_title = 0
            best_term_score = 0
            best_term_matched = ""
            for term in clean_terms:
                if re.search(rf'\b{re.escape(term)}', t_low):
                    if term in tokens:
                        term_score = 1600
                    elif term in query_variants:
                        term_score = 1450
                    else:
                        term_score = 1350
                    if term_score > best_term_score:
                        best_term_score = term_score
                        best_term_matched = term
                    if term in substantive_tokens or get_canonical_italian_form(term) in substantive_tokens:
                        matched_subs_in_title += 1

            if best_term_score > 0:
                if len(substantive_tokens) >= 2 and matched_subs_in_title >= 2:
                    best_term_score += 600
                if cp_code not in lexical_cp_scores or best_term_score > lexical_cp_scores[cp_code]["score"]:
                    lexical_cp_scores[cp_code] = {
                        "score": best_term_score,
                        "origin": "lexical",
                        "details": f"Match termine '{best_term_matched}' in titolo CP: '{cp_title}'"
                    }

    # 1.2 Query SQL mirata su SQLite per ADA pertinenti (titoli, codici CP, processi, settore)
    sql_conditions = []
    sql_params = []
    for term in clean_terms[:12]:
        sql_conditions.append("(titolo_ada LIKE ? OR codici_cp LIKE ? OR processo LIKE ? OR sequenza LIKE ? OR settore LIKE ?)")
        sql_params.extend([f"%{term}%", f"%{term}%", f"%{term}%", f"%{term}%", f"%{term}%"])

    if sql_conditions:
        with closing(sqlite3.connect(DB_PATH)) as conn:
            cur = conn.cursor()
            sql_query = f"""
                SELECT codice_ada, titolo_ada, codici_cp, processo, sequenza, settore
                FROM adas
                WHERE {" OR ".join(sql_conditions)}
            """
            cur.execute(sql_query, sql_params)
            ada_rows = cur.fetchall()

        for row in ada_rows:
            c_ada, tit_ada, cp_json, proc, seq, sett = row
            text_to_check = f"{tit_ada} {proc} {seq} {sett}".lower()

            matched_terms_ada = [term for term in clean_terms if re.search(rf'\b{re.escape(term)}', text_to_check)]
            if matched_terms_ada:
                cps = json.loads(cp_json) if cp_json else []
                for cp in cps:
                    c_code = cp.get('codice_cp', '').strip()
                    if not c_code or c_code not in cp_titles:
                        continue
                    if any(t in tokens for t in matched_terms_ada):
                        score = 1150
                    elif any(t in query_variants for t in matched_terms_ada):
                        score = 1050
                    else:
                        score = 950
                    if len(substantive_tokens) >= 2 and sum(1 for t in substantive_tokens if t in matched_terms_ada) >= 2:
                        score += 500
                    if c_code not in lexical_cp_scores or score > lexical_cp_scores[c_code]["score"]:
                        lexical_cp_scores[c_code] = {
                            "score": score,
                            "origin": "lexical",
                            "details": f"Match ADA {c_ada} ('{tit_ada}') su {matched_terms_ada[:2]}"
                        }

    # =========================================================================
    # FASE 2: RICERCA SEMANTICA CON FAISS E SBARRAMENTO RIGOROSO (Threshold)
    # =========================================================================
    semantic_cp_scores = {}
    SEMANTIC_THRESHOLD = 0.55  # Sbarramento rigoroso: sotto 0.55 viene escluso categoricamente

    if HAS_SEMANTIC and embedder is not None and faiss_index is not None and len(q_clean) >= 2:
        try:
            # Ancora l'embedding alla forma canonica singolare per stabilizzare la semantica (es. cuochi -> cuoco)
            faiss_q = canonical_q_clean if canonical_q_clean else q_clean
            q_vec = get_query_embedding(f"Professione: {faiss_q}")
            if q_vec is not None and faiss_index.ntotal > 0:
                k = min(50, faiss_index.ntotal)
                D, I = faiss_index.search(q_vec, k)
                top_scores = D[0]
                top_indices = I[0]

                is_l2 = (faiss_index.metric_type == faiss.METRIC_L2)
                for dist_val, idx in zip(top_scores, top_indices):
                    if 0 <= idx < len(corpus_ada_ids):
                        ada_code = corpus_ada_ids[idx]
                        if is_l2:
                            sim = max(0.0, 1.0 - (dist_val / 2.0))
                        else:
                            sim = float(dist_val)

                        # Sbarramento basato su punteggio di similarità
                        if sim >= SEMANTIC_THRESHOLD:
                            sem_score = int(sim * 1000)
                            for cp in ada_to_cps.get(ada_code, []):
                                if cp not in lexical_cp_scores:
                                    if cp not in semantic_cp_scores or sem_score > semantic_cp_scores[cp]["score"]:
                                        semantic_cp_scores[cp] = {
                                            "score": sem_score,
                                            "origin": "semantic",
                                            "sim": sim,
                                            "details": f"FAISS sim={sim:.4f} via ADA {ada_code}"
                                        }
        except Exception as e:
            logging.exception("Errore durante la comparazione semantica FAISS")

    # =========================================================================
    # FASE 3: RICALIBRATURA DELL'ORDINAMENTO (Merge Finale)
    # =========================================================================
    final_ranked = []
    # 1. In cima assoluta: professioni dal match testuale esatto (SQLite), ordinate per punteggio decrescente
    for cp, info in sorted(lexical_cp_scores.items(), key=lambda x: x[1]["score"], reverse=True):
        final_ranked.append((cp, info["score"], info["origin"], info["details"]))

    # 2. Subito sotto: professioni semantiche che hanno superato lo sbarramento FAISS
    for cp, info in sorted(semantic_cp_scores.items(), key=lambda x: x[1]["score"], reverse=True):
        final_ranked.append((cp, info["score"], info["origin"], info["details"]))

    print(f"--> TOTALE RISULTATI DOPO SBARRAMENTO: {len(final_ranked)} professioni (Lexical: {len(lexical_cp_scores)}, Semantic: {len(semantic_cp_scores)})")
    for r_idx, (cp, score, origin, details) in enumerate(final_ranked[:15], 1):
        print(f"    [{origin.upper():8}] #{r_idx:02d} CP {cp} (Score: {score:4d}) - {cp_titles.get(cp, '')} -> {details}")

    if not final_ranked:
        return jsonify([])

    # Limite massimo di visualizzazione: non forza 25 risultati, ma rispetta quanti ne hanno passato il filtro
    top_ranked = final_ranked[:25]
    top_cp_codes = [cp for cp, _, _, _ in top_ranked]

    # =========================================================================
    # FASE 4: ESTREMA OTTIMIZZAZIONE SQL (Lazy Extraction)
    # =========================================================================
    needed_ada_codes = set()
    for cp in top_cp_codes:
        needed_ada_codes.update(cp_ada_mapping.get(cp, []))

    extracted_adas = {}
    if needed_ada_codes:
        with closing(sqlite3.connect(DB_PATH)) as conn:
            cur = conn.cursor()
            placeholders = ",".join("?" for _ in needed_ada_codes)
            cur.execute(f"""
            SELECT codice_ada, titolo_ada, descrizione, settore, processo, sequenza, competenze, risultati_attesi
            FROM adas
            WHERE codice_ada IN ({placeholders})
            """, list(needed_ada_codes))
            rows = cur.fetchall()

        for row in rows:
            c_ada, t_ada, desc, sett, proc, seq, comp_json, ris_json = row
            extracted_adas[c_ada] = {
                "codice_ada": c_ada,
                "titolo_ada": t_ada,
                "sep": sett or "N/D",
                "processo": proc or "N/D",
                "sequenza": seq or "N/D",
                "attivita": json.loads(comp_json) if comp_json else [],
                "risultati": json.loads(ris_json) if ris_json else [],
                "ra_attivita": []
            }

        # Lettura read-only sicura da atlante_extra.db con pattern closing
        if os.path.exists(EXTRA_DB_PATH):
            try:
                with closing(sqlite3.connect(f"file:{EXTRA_DB_PATH}?mode=ro", uri=True)) as extra_conn:
                    extra_cur = extra_conn.cursor()
                    extra_cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='ada_attivita_ra'")
                    if extra_cur.fetchone():
                        placeholders = ",".join("?" for _ in needed_ada_codes)
                        extra_cur.execute(f"""
                        SELECT codice_ada, codice_ra, titolo_ra, id_attivita, titolo_attivita, ordine
                        FROM ada_attivita_ra
                        WHERE codice_ada IN ({placeholders})
                        ORDER BY codice_ada, codice_ra, ordine, id_attivita
                        """, list(needed_ada_codes))
                        extra_rows = extra_cur.fetchall()

                        grouped = {}
                        for c_ada, c_ra, t_ra, id_act, t_act, ord_val in extra_rows:
                            if c_ada not in grouped:
                                grouped[c_ada] = {}
                            if c_ra not in grouped[c_ada]:
                                grouped[c_ada][c_ra] = {
                                    "codice_ra": c_ra,
                                    "titolo_ra": t_ra,
                                    "attivita": []
                                }
                            grouped[c_ada][c_ra]["attivita"].append({
                                "id_attivita": id_act,
                                "titolo_attivita": t_act,
                                "ordine": ord_val
                            })

                        for c_ada, ra_dict in grouped.items():
                            if c_ada in extracted_adas:
                                extracted_adas[c_ada]["ra_attivita"] = list(ra_dict.values())
            except Exception as e:
                logging.warning(f"Lettura da atlante_extra.db non riuscita: {e}")

    top_results = []
    for cp in top_cp_codes:
        cp_adas = [extracted_adas[code] for code in cp_ada_mapping.get(cp, []) if code in extracted_adas]
        top_results.append({
            "codice_cp": cp,
            "titolo": cp_titles.get(cp, ""),
            "adas": cp_adas
        })

    return jsonify(top_results)

def find_available_port(start_port: int = 5000, max_port: int = 5050) -> int:
    """Trova la prima porta TCP libera partendo da start_port."""
    for p in range(start_port, max_port + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(('127.0.0.1', p))
                return p
            except OSError:
                continue
    return start_port

def setup_logging():
    """Verifica e assicura il logging su console e su file rotativo in APP_DATA_DIR/ricercada.log."""
    root_logger = logging.getLogger()
    if not any(isinstance(h, RotatingFileHandler) for h in root_logger.handlers):
        file_handler = RotatingFileHandler(
            LOG_FILE, maxBytes=2 * 1024 * 1024, backupCount=2, encoding="utf-8"
        )
        file_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        root_logger.addHandler(file_handler)
        logging.info(f"Logging su file inizializzato: {LOG_FILE}")

if __name__ == '__main__':
    multiprocessing.freeze_support()
    setup_logging()

    # C.3 Controllo istanza singola con attesa fino a 90s se prima istanza in avvio
    check_single_instance_and_wait_or_exit()

    port = find_available_port(5000, 5050)
    url = f"http://127.0.0.1:{port}"

    # Salva lock file e file porta per rilevamento istanza singola
    try:
        with open(LOCK_FILE, 'w', encoding='utf-8') as lf:
            json.dump({"pid": os.getpid(), "port": port, "started_at": time.time()}, lf)
    except Exception as e:
        logging.warning(f"Impossibile salvare il lock file {LOCK_FILE}: {e}")

    try:
        with open(PORT_FILE, 'w', encoding='utf-8') as pf:
            pf.write(str(port))
    except Exception as e:
        logging.warning(f"Impossibile salvare il file di porta {PORT_FILE}: {e}")

    # Pulizia dei file di stato all'uscita normale
    def _cleanup_state_files():
        for fpath in (PORT_FILE, LOCK_FILE):
            try:
                if os.path.exists(fpath):
                    os.remove(fpath)
            except Exception:
                pass

    atexit.register(_cleanup_state_files)

    print(f"Avvio {APP_NAME} su {url}...")
    logging.info(f"Avvio {APP_NAME} su {url}")

    # 1. Avvia SUBITO il server HTTP minimale per la schermata di attesa
    loading_srv = start_loading_server(port)

    # 2. Apre SUBITO il browser sulla pagina di attesa (< 0.3s)
    try:
        webbrowser.open(url)
    except Exception as e:
        logging.warning(f"Apertura browser fallita: {e}")

    # 3. Carica in memoria i metadati e il modello linguistico mentre l'utente vede lo splash screen
    if is_setup_completed():
        try:
            load_from_sqlite()
        except Exception as e:
            logging.exception(f"Errore durante il caricamento dati da SQLite: {e}")

    # 4. Arresta il server minimale e rilascia la porta per Flask
    stop_loading_server(loading_srv)

    # Handover resiliente con retry per garantire il rilascio del socket da parte del SO
    max_bind_retries = 10
    try:
        for attempt in range(max_bind_retries):
            try:
                app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False, threaded=True)
                break
            except OSError as e:
                if attempt < max_bind_retries - 1:
                    logging.warning(f"Porta {port} occupata in TIME_WAIT, attesa rilascio ({attempt+1}/{max_bind_retries}): {e}")
                    time.sleep(0.3)
                else:
                    logging.error(f"Errore definitivo di bind sulla porta {port}: {e}")
                    raise
    finally:
        _cleanup_state_files()


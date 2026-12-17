import os
import sys
import shutil
import PyInstaller.__main__

# Costante univoca per il nome dell'applicazione (tenere allineata con app.py)
APP_NAME = "RicercADA"

def get_dir_size(start_path: str) -> int:
    """Calcola la dimensione totale in byte di una directory ricorsivamente."""
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(start_path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if not os.path.islink(fp):
                total_size += os.path.getsize(fp)
    return total_size

def verify_preconditions(project_root: str):
    """Verifica la presenza dei file obbligatori e delle cartelle opzionali prima della build."""
    print("=" * 60)
    print(f"VERIFICA PRECONDIZIONI PER IL PACKAGING DI {APP_NAME}")
    print("=" * 60)

    # 1. Verifica template Flask (OBBLIGATORIO)
    templates_dir = os.path.join(project_root, "templates")
    if not os.path.isdir(templates_dir) or not os.listdir(templates_dir):
        raise FileNotFoundError(f"ERRORE: Cartella templates mancante o vuota in: {templates_dir}")
    print(f"[OK] Cartella templates presente ({len(os.listdir(templates_dir))} file).")

    # 2. Verifica icona applicazione (OBBLIGATORIO)
    ico_path = os.path.join(project_root, "ricercada.ico")
    if not os.path.isfile(ico_path):
        raise FileNotFoundError(f"ERRORE: File icona {ico_path} mancante!")
    print(f"[OK] Icona {ico_path} presente ({os.path.getsize(ico_path):,} byte).")

    # 3. Verifica app.py (OBBLIGATORIO)
    app_py = os.path.join(project_root, "app.py")
    if not os.path.isfile(app_py):
        raise FileNotFoundError(f"ERRORE: Entry point app.py mancante in: {app_py}")
    print(f"[OK] Entry point app.py presente ({os.path.getsize(app_py):,} byte).")

    # 4. Verifica seed_data (OPZIONALE)
    seed_dir = os.path.join(project_root, "seed_data")
    required_seed_files = ["inapp_cache.db", "ada_index.faiss", "inapp_embeddings_ids.json"]
    has_seed = False
    if os.path.isdir(seed_dir) and all(
        os.path.isfile(os.path.join(seed_dir, f)) and os.path.getsize(os.path.join(seed_dir, f)) > 0
        for f in required_seed_files
    ):
        has_seed = True
        print(f"[OK] Cartella seed_data presente e integra con tutti i file richiesti.")
    else:
        print(f"[AVVISO] Cartella seed_data mancante o incompleta in: {seed_dir}")
        print("         L'eseguibile risultante non sarà offline-ready e all'avvio richiederà la procedura di /setup (connessione internet necessaria).")

    # 5. Verifica cartella modello offline (OPZIONALE)
    model_dir = os.path.join(project_root, "models", "paraphrase-multilingual-MiniLM-L12-v2")
    model_weight = os.path.join(model_dir, "model.safetensors")
    has_model = False
    if os.path.isdir(model_dir) and os.path.isfile(model_weight) and os.path.getsize(model_weight) >= 100_000_000:
        has_model = True
        model_size_mb = get_dir_size(model_dir) / (1024 * 1024)
        print(f"[OK] Modello linguistico offline presente in {model_dir} ({model_size_mb:.2f} MB).")
    else:
        print(f"[AVVISO] Cartella modello offline mancante o incompleta in: {model_dir}")
        print("         L'eseguibile risultante non avrà il modello integrato e la ricerca semantica sarà disabilitata.")

    print("=" * 60)
    return has_seed, has_model

def build():
    project_root = os.path.dirname(os.path.abspath(__file__))
    has_seed, has_model = verify_preconditions(project_root)

    if "--dry-run" in sys.argv or "--check-only" in sys.argv:
        print("\n[DRY-RUN] Verifica precondizioni completata con successo. Uscita senza avviare PyInstaller.")
        return

    sep = os.pathsep  # ';' su Windows

    # Costruzione percorsi --add-data (escludendo .ico da --add-data come da specifica)
    templates_src = os.path.join(project_root, "templates")
    ico_path = os.path.join(project_root, "ricercada.ico")

    args = [
        os.path.join(project_root, "app.py"),
        f"--name={APP_NAME}",
        "--onedir",
        "--clean",
        "--noconfirm",
        "--noconsole",
        f"--icon={ico_path}",
        f"--add-data={templates_src}{sep}templates",
        "--collect-all=sentence_transformers",
        "--collect-all=transformers",
        "--collect-all=tokenizers",
        "--collect-all=faiss",
        "--collect-all=ijson",
        "--collect-all=snowballstemmer",
        "--collect-data=certifi",
        "--hidden-import=torch",
        "--hidden-import=numpy",
        "--hidden-import=sqlite3",
        "--hidden-import=ijson.backends.yajl2_c",
        "--hidden-import=snowballstemmer",
    ]

    # Inclusione dati opzionali solo se effettivamente presenti
    if has_seed:
        seed_data_src = os.path.join(project_root, "seed_data")
        args.append(f"--add-data={seed_data_src}{sep}seed_data")
    else:
        print("[BUILD INFO] Esclusa inclusione seed_data dal bundle.")

    if has_model:
        model_src = os.path.join(project_root, "models", "paraphrase-multilingual-MiniLM-L12-v2")
        args.append(f"--add-data={model_src}{sep}models{os.sep}paraphrase-multilingual-MiniLM-L12-v2")
    else:
        print("[BUILD INFO] Esclusa inclusione modello offline dal bundle.")

    print("\n[BUILD] Avvio compilazione PyInstaller con i seguenti argomenti:")
    for arg in args:
        print(f"  {arg}")
    print("\nCompilazione in corso, attendere...\n")

    PyInstaller.__main__.run(args)

    dist_dir = os.path.join(project_root, "dist", APP_NAME)
    if os.path.isdir(dist_dir):
        total_size_mb = get_dir_size(dist_dir) / (1024 * 1024)
        exe_path = os.path.join(dist_dir, f"{APP_NAME}.exe")
        print("=" * 60)
        print("COMPILAZIONE COMPLETATA CON SUCCESSO!")
        print(f"Cartella output: {dist_dir}")
        print(f"Eseguibile: {exe_path} (esiste: {os.path.isfile(exe_path)})")
        print(f"Dimensione totale build: {total_size_mb:.2f} MB")
        print("=" * 60)
    else:
        print(f"[WARN] Cartella dist/{APP_NAME} non trovata al termine dell'esecuzione.")

if __name__ == '__main__':
    build()

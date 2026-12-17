#!/usr/bin/env python3
"""
Download del modello linguistico sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
per l'esecuzione offline di RicercADA.
La libreria huggingface_hub è inclusa come dipendenza di sentence-transformers.
"""

import os
import sys
import inspect
from huggingface_hub import snapshot_download

MODEL_REPO_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    target_dir = os.path.join(project_root, "models", "paraphrase-multilingual-MiniLM-L12-v2")

    safetensors_file = os.path.join(target_dir, "model.safetensors")
    if os.path.isdir(target_dir) and os.path.isfile(safetensors_file) and os.path.getsize(safetensors_file) > 100_000_000:
        print(f"[OK] Il modello linguistico offline è già presente in:\n  {target_dir}")
        print("Nessun download necessario.")
        return 0

    print("=" * 70)
    print("DOWNLOAD MODELLO LINGUISTICO OFFLINE PER RICERCADA")
    print(f"Repository: {MODEL_REPO_ID}")
    print(f"Destinazione: {target_dir}")
    print("=" * 70)

    os.makedirs(target_dir, exist_ok=True)

    kwargs = {
        "repo_id": MODEL_REPO_ID,
        "local_dir": target_dir,
        "ignore_patterns": ["*.onnx*", "onnx/*", "openvino/*", "*.openvino*"],
    }

    # Compatibilità con versioni precedenti di huggingface_hub (< 0.20)
    sig = inspect.signature(snapshot_download)
    if "local_dir_use_symlinks" in sig.parameters:
        kwargs["local_dir_use_symlinks"] = False

    try:
        snapshot_download(**kwargs)
        print("\n[SUCCESS] Download completato con successo!")
        print(f"I file del modello sono pronti in: {target_dir}")
        return 0
    except Exception as e:
        print(f"\n[ERRORE] Download fallito: {e}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())

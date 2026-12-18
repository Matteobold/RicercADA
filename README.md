<p align="center">
  <img src="assets/logo.png" alt="Logo RicercADA" width="160">
</p>
<h1 align="center">RicercADA</h1>
<p align="center">Consultazione offline dell'Atlante del Lavoro INAPP con ricerca ibrida lessicale e semantica.</p>

---

## Cos'è RicercADA

**RicercADA** è un'applicazione desktop per Windows concepita per consentire la consultazione rapida, intelligente e completamente offline dell'**Atlante del Lavoro e delle Qualificazioni INAPP** (Istituto Nazionale per l'Analisi delle Politiche Pubbliche).

L'applicazione integra un motore di **ricerca ibrida a doppio canale**:
1. **Ricerca lessicale e morfologica**: interrogazione SQLite ad alte prestazioni con normalizzazione flessibile singolare/plurale (stemmer italiano `snowballstemmer`, varianti morfologiche e corrispondenze esatte con priorità massima).
2. **Ricerca concettuale e semantica**: ricerca vettoriale basata su embedding multilingua (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) ed indice **FAISS** montato in memoria tramite Memory Mapping (`IO_FLAG_MMAP`), con soglia rigorosa di sbarramento (0.55) per azzerare i falsi positivi.

Al primo avvio, l'interfaccia si avvia servendo una schermata di attesa minimale e apre in automatico il browser predefinito mentre carica i modelli in memoria in background.

---

## Anteprima dell'Interfaccia

### 1. Primo avvio e caricamento in background
![Schermata di primo avvio RicercADA](assets/Accensione.png)
Al primo avvio dell'applicazione si apre immediatamente una schermata di attesa minimale mentre il database locale e il modello semantico vengono caricati in memoria in background. Negli avvii successivi l'accesso all'interfaccia è diretto.

### 2. Interfaccia principale
![Schermata principale di ricerca](assets/ricerca.png)
Interfaccia pulita e centrata, progettata per la consultazione rapida per codice CP o nome professione, con accesso immediato alle impostazioni e alla chiusura sicura del server locale.

### 3. Ricerca istantanea per professione e filtri SEP
![Ricerca per professione cuochi](assets/ricerca-cuochi.png)
Digitando una professione (anche parziale), RicercADA restituisce subito le figure pertinenti con codice CP, elenco delle Aree di Attività (ADA) espandibili e filtri dinamici per Settore Economico Professionale (SEP).

### 4. Ricerca semantica e concettuale
![Ricerca semantica per ambito cucina](assets/ricerca-cucina.png)
Cercando un concetto o un ambito lavorativo (es. "cucina"), il motore ibrido individua le professioni e le ADA correlate distribuite nei diversi settori SEP, superando i limiti della ricerca per parola chiave esatta.

### 5. Aggiornamento del database locale dalle Impostazioni
![Pannello impostazioni e aggiornamento database](assets/aggiornamento-db.png)
Per aggiornare l'archivio ufficiale INAPP e ricalcolare gli embeddings vettoriali in locale è sufficiente aprire il pannello Impostazioni (icona ingranaggio in basso a sinistra), da cui è anche possibile cambiare tema e arrestare in sicurezza il server locale.

### 6. Tema chiaro
![Interfaccia in modalità chiara](assets/tema-chiaro.png)
L'interfaccia supporta nativamente sia la modalità scura sia la modalità chiara, attivabile in qualsiasi momento dal pannello Impostazioni.

---

## Requisiti

- **Sistema operativo**: Windows 10 / Windows 11 (64 bit)
- Windows richiede Microsoft Visual C++ Redistributable x64 (incluso nell'installer)
- **Python**: 3.10 o superiore (testato e verificato su **Python 3.14.8 a 64 bit**)
- **Browser web moderno**: Edge, Chrome, Firefox, Brave

---

## Installazione da sorgente

1. **Clonare la repository**:
   ```bash
   git clone https://github.com/Matteobold/RicercADA.git
   cd RicercADA
   ```

2. **Creare e attivare un ambiente virtuale**:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Installare le dipendenze**:
   Per evitare l'installazione di pacchetti CUDA pesanti (oltre 3-4 GB), installare PyTorch in versione CPU esplicita:
   ```powershell
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

4. **Scaricare il modello linguistico locale**:
   Per abilitare la ricerca semantica offline, eseguire lo script di download:
   ```powershell
   python scripts/download_model.py
   ```
   *Nota*: lo script utilizza la libreria `huggingface_hub`, installata automaticamente come dipendenza di `sentence-transformers`. Il modello verrà salvato in `models/paraphrase-multilingual-MiniLM-L12-v2/` per consentire l'utilizzo offline.

---

## Dati e Inizializzazione

La repository **non include** file di database né indici vettoriali precompilati. 

Al primo avvio dell'applicazione da sorgente:
1. RicercADA rileva automaticamente l'assenza dell'archivio locale e reindirizza il browser alla pagina di configurazione guidata (`/setup`).
2. Tramite una connessione a Internet attiva, la procedura scarica i dati ufficiali aggiornati dall'API pubblica dell'Atlante INAPP, compila il database SQLite locale e genera l'indice vettoriale FAISS.
3. I file di lavoro vengono memorizzati nella cartella utente di sistema:
   `%LOCALAPPDATA%\RicercADA` (ad es. `C:\Users\<Utente>\AppData\Local\RicercADA`).

Una volta terminata l'inizializzazione, l'applicazione funziona **completamente offline** senza necessità di connessione a Internet.

---

## Esecuzione

Avviare l'applicazione dal terminale (con l'ambiente virtuale attivato):

```powershell
python app.py
```

All'avvio, l'applicazione apre automaticamente il browser su `http://127.0.0.1:5000`.

---

## Build Eseguibile e Installer

### 1. Compilazione standalone con PyInstaller

Per generare l'eseguibile standalone (cartella `dist\RicercADA\`):

```powershell
pip install -r requirements-build.txt
python build_app.py
```

Se nella cartella del progetto sono presenti `seed_data/` e `models/`, lo script li includerà nel bundle rendendo l'eseguibile immediatamente pronto per l'uso offline. In loro assenza, lo script mostrerà un avviso e compilerà l'applicazione in modalità con configurazione online al primo avvio.

### 2. Creazione dell'Installer con Inno Setup

Per generare l'installer Windows di rilascio (`output\RicercADA_Setup.exe`):
1. Installare [Inno Setup 6](https://jrsoftware.org/isdl.php).
2. Compilare il file di configurazione:
   ```powershell
   & "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" ricercada.iss
   ```

*Nota*: L'eseguibile compilato e l'installer non sono tracciati nel repository git, possono essere distribuiti tramite le **Releases** su GitHub.

---

## Avviso sui dati

Fonte dati: Atlante del Lavoro INAPP, licenza CC BY-NC 4.0.

I dati consultabili tramite questo software sono tratti dall'**Atlante del Lavoro e delle Qualificazioni** gestito dall'**INAPP** (Istituto Nazionale per l'Analisi delle Politiche Pubbliche).

- Il presente progetto software è un visualizzatore autonomo e **non è in alcun modo affiliato, sponsorizzato o approvato da INAPP**.
- L'utente finale è l'unico responsabile del rispetto dei termini di utilizzo, delle condizioni di licenza e delle clausole di riuso stabilite dalla fonte ufficiale per i dati dell'Atlante del Lavoro.

---

## Licenza

Il codice sorgente del progetto è distribuito sotto licenza open source **MIT**. Consultare il file [LICENSE](LICENSE) per i termini completi.

# Computer-Vision

Αυτος ο οδηγος ειναι για ατομα που ξεκινανε τωρα με Git/GitHub.

## Τι ειναι τι (πολυ απλα)

1. `master`: το branch που θελουμε να ειναι παντα ετοιμο για deploy (σταθερο).
2. `main`: το branch οπου μαζευονται οι καθημερινες αλλαγες απο τα feature branches.
3. `feature/...`: μικρο branch για καθε δουλεια (π.χ. νεο feature, bug fix, docs).
4. Pull Request (PR): αιτημα στο GitHub για να μπουν αλλαγες απο ενα branch σε αλλο.

## Ρυθμιση περιβαλλοντος Python

Υπαρχει script `dev_env.sh` που κανει αυτοματα:

1. Δημιουργια `.venv` αν δεν υπαρχει.
2. Activate του `.venv` στο τρεχον terminal.
3. Install `poetry` αν λειπει.
4. Install dependencies με `poetry install`.

Τρεξε:

```bash
source ./dev_env.sh
```

Σημαντικο: να το τρεχεις με `source` και οχι με `./dev_env.sh`.

## Ιδιες εκδοσεις για ολη την ομαδα

Για να εχετε ολοι το ιδιο περιβαλλον:

1. Κραταμε στο repo τα `pyproject.toml` και `poetry.lock`.
2. Κανουμε install παντα απο το lock file.
3. Χρησιμοποιουμε project-local `.venv` (μεσα στο repo).

### Windows (PowerShell)

Απο το root του project:

```powershell
python -m pip install poetry
python -m poetry config virtualenvs.in-project true --local
python -m poetry install --sync
```

Μετα, για ενεργοποιηση του venv:

```powershell
.\.venv\Scripts\Activate.ps1
```

Ελεγχος:

```powershell
python -m poetry env info --path
python -m poetry run python -c "import torch, matplotlib; print(torch.__version__, matplotlib.__version__)"
```

### Αν θελω να φτιαξω venv χειροκινητα (χωρις script)

Απο το root του project:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install poetry
poetry install
```

Ελεγχος οτι ολα ειναι σωστα:

```bash
which python
python -V
poetry --version
```

Για απενεργοποιηση του venv:

```bash
deactivate
```

## Πως ανοιγω και τρεχω Notebook (Jupyter)

### 1) Ενεργοποιω το περιβαλλον

```bash
source ./dev_env.sh
```

### 2) Εγκαθιστω Jupyter (μια φορα)

```bash
poetry add --group dev notebook ipykernel
```

### 3) Ανοιγω Notebook

Εχεις 2 επιλογες:

1. Με VS Code: ανοιγεις ενα αρχειο `.ipynb` και το VS Code το ανοιγει σαν notebook editor.
2. Με browser:

```bash
poetry run jupyter notebook
```

### 4) Επιλεγω σωστο kernel

Στο notebook, επελεξε kernel που δειχνει το Python απο το `.venv` του project.

Αν δεν το βλεπεις, τρεξε:

```bash
poetry run python -m ipykernel install --user --name computer-vision --display-name "Python (.venv) - Computer-Vision"
```

Και μετα ξαναδιαλεξε kernel στο notebook.

### 5) Πως το τρεχω

1. Ανοιγεις το notebook.
2. Πατας `Run All` για ολα τα κελια ή `Shift+Enter` για το τρεχον κελι.
3. Αν βγει σφαλμα για library, εγκαθιστας το package και ξανατρεχεις:

```bash
poetry add <package-name>
```

## Η καθημερινη διαδικασια (βημα-βημα)

### 1) Πηγαινω στο main και το ενημερωνω

```bash
git switch main
git pull origin main
```

### 2) Φτιαχνω νεο branch για τη δουλεια μου

Παραδειγμα:

```bash
git switch -c feature/add-login-page
```

### 3) Κανω αλλαγες και commit

```bash
git add .
git commit -m "feat: add login page"
```

### 4) Ανεβαζω το branch στο GitHub

```bash
git push -u origin feature/add-login-page
```

### 5) Ανοιγω Pull Request προς main

Στο GitHub:

1. Βρισκω το branch που ανεβασα.
2. Παταω "Compare & pull request".
3. Επιβεβαιωνω οτι ειναι `feature/add-login-page -> main`.
4. Προσθετω τιτλο/περιγραφη και δημιουργω το PR.

### 6) Μετα το merge

```bash
git switch main
git pull origin main
git branch -d feature/add-login-page
```

## Διαγραμμα GitHub Flow

Το παρακατω διαγραμμα δειχνει τη βασικη ροη που ακολουθουμε:

```mermaid
flowchart TD
	A[Start: Ενημερωμενο main] --> B[Create feature branch]
	B --> C[Code αλλαγες στο feature branch]
	C --> D[Commit]
	D --> E[Push στο GitHub]
	E --> F[Open Pull Request προς main]
	F --> G[Code Review και Checks]
	G --> H{Εγκριθηκε;}
	H -- Ναι --> I[Merge στο main]
	H -- Οχι --> C
	I --> J[Delete feature branch]
	J --> K[Επομενο task]
	K --> B
```

Συντομα:

1. Ξεκινας απο `main`.
2. Δουλευεις σε δικο σου `feature/*` branch.
3. Κανεις PR προς `main`.
4. Μετα το review γινεται merge.
5. Σβηνεις το feature branch και συνεχιζεις στο επομενο task.

## Release: πως παει το main στο master

Οταν το `main` ειναι δοκιμασμενο και θελουμε deploy, περναμε το `main` στο `master`.

```bash
git switch master
git pull origin master
git merge --ff-only origin/main
git push origin master
```

Το `--ff-only` προστατευει απο "περιεργα" merges και κραταει καθαρο ιστορικο.

## Γρηγορο cheat sheet

```bash
# setup python env
source ./dev_env.sh

# start new work
git switch main
git pull origin main
git switch -c feature/my-task

# commit and push
git add .
git commit -m "feat: my change"
git push -u origin feature/my-task
```

## Κανόνες που προτεινονται στο GitHub

1. `master`: οχι direct push, μονο PR, και required checks.
2. `main`: οχι direct push, μονο PR, και required checks.
3. Merges στο `master` μονο απο `main`.

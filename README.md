# Computer-Vision

Οδηγος για το τοπικο περιβαλλον αναπτυξης με `venv` και `Poetry`.

## Τι εχει στηθει

Εχει προστεθει το script `dev_env.sh` που:

1. Δημιουργει το τοπικο virtual environment `.venv` αν δεν υπαρχει.
2. Κανει activate το `.venv` στο ιδιο shell.
3. Ελεγχει αν υπαρχει `poetry`.
4. Αν δεν υπαρχει, το εγκαθιστα αυτοματα.
5. Κανει install των dependencies και του project με `poetry install`.

## Πρωτη φορα

Απο το root του project τρεχεις:

```bash
source ./dev_env.sh
```

Με αυτο:

- Θα γινει setup του περιβαλλοντος.
- Θα μεινει ενεργο το venv στο τρεχον terminal.

## Καθε φορα που ανοιγεις νεο terminal

Τρεχεις ξανα:

```bash
source ./dev_env.sh
```

## Σημαντικο

Μην το τρεχεις ως `./dev_env.sh`, γιατι το activation δεν θα μεινει στο shell σου.

Σωστο:

```bash
source ./dev_env.sh
```

Λαθος:

```bash
./dev_env.sh
```

## Χρησιμες εντολες

- Απενεργοποιηση venv:

```bash
deactivate
```

- Ελεγχος οτι εισαι στο σωστο Python:

```bash
which python
python -V
```

- Ελεγχος Poetry:

```bash
poetry --version
```

# Symptom Checker Chatbot — Fixed

## Run it
```
pip install pandas numpy scikit-learn
python3 chatbot.py
```
(Optional, for translation/speech: `pip install google_trans_new pyttsx3` — the
script works fine without them, it just skips those features.)

To regenerate the datasets from scratch:
```
python3 make_datasets.py
```

## What was wrong with the original notebook
1. **`../input/...` paths only exist on Kaggle.** No `Training.csv`, `Testing.csv`,
   `symptom_Description.csv`, `Symptom_severity.csv`, or `symptom_precaution.csv`
   were included — the notebook couldn't run anywhere else. `make_datasets.py`
   now generates all five, built from 12 diseases with medically-sensible
   symptom profiles (so the decision tree has real signal, not noise).
2. **`check_pattern()` crashed on no match.** The fallback branch did
   `return ptr, item`, but `item` only exists if the `for` loop ran — with an
   empty/no-match case this raised `NameError`. Fixed to return `(0, [])`.
3. **`sec_predict()` re-read a Kaggle-only CSV path** instead of reusing the
   already-loaded `training` DataFrame. Fixed to reuse it.
4. **Dead/broken code at the end of the notebook:**
   - A second `dtreeviz` call referencing an undefined `iris` and `X`.
   - An SVM support-vector plot block calling `clf.support_vectors_`, which
     doesn't exist on a `DecisionTreeClassifier` (only `SVC`) — plus undefined
     `X_train`/`plt`. This model was never an SVM, so the block could never
     have worked. Removed.
5. **`pyttsx3` (text-to-speech) and `google_trans_new` (translation)** require
   a local audio engine / a live translate endpoint. Both are now optional —
   the bot degrades to English-only, no-speech instead of crashing on import
   or on a network call.
6. **All `input()` calls crashed with `EOFError`** when there's no stdin
   (e.g. automated runs). Wrapped in a `safe_input()` helper that returns
   `""` instead.
7. Stray top-level `pip install ...` lines (only valid in a notebook cell,
   not a `.py` file) and unused variables were removed; imports consolidated
   at the top.

## Note on the data
The original Kaggle "Disease Prediction Using Machine Learning" dataset
wasn't accessible from this environment, so I built an equivalent 12-disease,
39-symptom dataset with realistic core/optional symptom groupings. Swap in
the real Kaggle CSVs (same column layout: symptom columns + `prognosis`) if
you have access to them — no code changes needed.

Cross-validation accuracy on the synthetic data: ~97-98%.

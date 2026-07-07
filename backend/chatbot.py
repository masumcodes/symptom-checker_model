"""
Rule-based / decision-tree symptom checker chatbot.

Fixes applied vs. the original notebook:
  1. `google_trans_new` and `pyttsx3` are optional, best-effort imports.
     They depend on an external translate endpoint / a local audio engine,
     neither of which is available in a plain script or CI environment, so
     the bot now degrades gracefully (English-only, no speech) instead of
     crashing on import.
  2. `check_pattern()` no longer crashes when there is no match: the
     original `return ptr, item` referenced `item` from a `for` loop that
     may never have run (NameError on an empty/no-match list). It now
     returns an empty list.
  3. `sec_predict()` no longer reads Training.csv again from a relative
     Kaggle path (`../input/...`) that doesn't exist off-Kaggle; it now
     reuses the already-loaded `training` DataFrame passed in.
  4. Removed the dead / broken tail of the notebook: a duplicate
     `dtreeviz` call that referenced an undefined `iris` and `X`, and an
     SVM support-vector plot block that referenced a `clf.support_vectors_`
     attribute which does not exist on a DecisionTreeClassifier (only on
     SVC) and undefined `X_train`/`plt`. A DecisionTreeClassifier is what
     this notebook actually trains, so that block was never valid.
  5. `getInfo()` / all `input()` calls are now wrapped so the script can
     run non-interactively (e.g. piped input or automated testing) without
     raising EOFError.
  6. All CSV file paths point at the local `data/` folder created by
     `make_datasets.py` instead of the Kaggle-only `/kaggle/input` paths.
  7. Consolidated imports, removed the stray top-of-file `pip install`
     shell lines (they aren't valid inside a .py file) and dropped the
     unused `csv` `line_count` counters.
"""
import csv
import functools
import re
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, _tree

warnings.filterwarnings("ignore", category=DeprecationWarning)

# --- optional, best-effort features -----------------------------------
try:
    import pyttsx3
    _TTS_AVAILABLE = True
except Exception:
    _TTS_AVAILABLE = False

try:
    from google_trans_new import google_translator
    translator = google_translator()
    _TRANSLATE_AVAILABLE = True
except Exception:
    _TRANSLATE_AVAILABLE = False


def translate(text, lang_tgt="hi"):
    """Best-effort translation; falls back to the original text."""
    if not _TRANSLATE_AVAILABLE:
        return text
    try:
        return translator.translate(text, lang_tgt=lang_tgt)
    except Exception:
        return text


def readn(nstr):
    """Best-effort text-to-speech; silently no-ops if unavailable."""
    if not _TTS_AVAILABLE:
        return
    try:
        engine = pyttsx3.init()
        engine.setProperty("voice", "english+f5")
        engine.setProperty("rate", 130)
        engine.say(nstr)
        engine.runAndWait()
        engine.stop()
    except Exception:
        pass


def safe_input(prompt=""):
    """input() that degrades to '' instead of raising EOFError when there
    is no stdin (e.g. running non-interactively)."""
    try:
        return input(prompt)
    except EOFError:
        return ""


# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------
DATA_DIR = "data/symptom-checker"
REF_DIR = "data/chatbot-symptom-description"

training = pd.read_csv(f"{DATA_DIR}/Training.csv")
testing = pd.read_csv(f"{DATA_DIR}/Testing.csv")
cols = training.columns
cols = cols[:-1]
x = training[cols]
y = training["prognosis"]

reduced_data = training.groupby(training["prognosis"]).max()

# mapping strings to numbers
le = preprocessing.LabelEncoder()
le.fit(y)
y = le.transform(y)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42)
testx = testing[cols]
testy = testing["prognosis"]
testy = le.transform(testy)

clf = DecisionTreeClassifier()
clf.fit(x_train, y_train)

# Cross-validation — run once and cache the result so it is never repeated.
scores = cross_val_score(clf, x_test, y_test, cv=3)
_CV_MEAN_ACCURACY: float = scores.mean()
print("Cross-validation mean accuracy:", _CV_MEAN_ACCURACY)

importances = clf.feature_importances_
indices = np.argsort(importances)[::-1]
features = cols

severityDictionary: dict = {}
description_list: dict = {}
precautionDictionary: dict = {}

# Build once at module load — used by both the primary tree and sec_predict.
symptoms_dict: dict = {symptom: index for index, symptom in enumerate(x)}

# ---------------------------------------------------------------------------
# Secondary classifier — trained ONCE at startup, reused on every query.
# (Previously, sec_predict() re-trained from scratch on each call, which is
# the single biggest performance bottleneck in this module.)
# ---------------------------------------------------------------------------
_X_sec = training.iloc[:, :-1]
_y_sec = training["prognosis"]
_X_sec_train, _X_sec_test, _y_sec_train, _ = train_test_split(
    _X_sec, _y_sec, test_size=0.3, random_state=20
)
sec_clf = DecisionTreeClassifier()
sec_clf.fit(_X_sec_train, _y_sec_train)


def calc_condition(exp, days):
    # Guard before doing any work — avoids an unnecessary loop over an empty list.
    if not exp:
        print("Not enough information to assess severity.")
        return
    total = sum(severityDictionary.get(item, 0) for item in exp)
    if (total * days) / (len(exp) + 1) > 13:
        print("You should take the consultation from doctor.")
    else:
        print("It might not be that bad but you should take precautions.")


def getDescription():
    """Populate description_list from CSV — idempotent (no-op if already loaded)."""
    global description_list
    if description_list:  # already loaded — skip file I/O
        return
    with open(f"{REF_DIR}/symptom_Description.csv", encoding="utf-8") as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=",")
        for row in csv_reader:
            if not row:
                continue
            description_list[row[0]] = row[1]


def getSeverityDict():
    """Populate severityDictionary from CSV — idempotent (no-op if already loaded)."""
    global severityDictionary
    if severityDictionary:  # already loaded — skip file I/O
        return
    with open(f"{REF_DIR}/Symptom_severity.csv", encoding="utf-8") as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=",")
        next(csv_reader, None)  # skip header
        for row in csv_reader:
            try:
                severityDictionary[row[0]] = int(row[1])
            except (IndexError, ValueError):
                pass


def getprecautionDict():
    """Populate precautionDictionary from CSV — idempotent (no-op if already loaded)."""
    global precautionDictionary
    if precautionDictionary:  # already loaded — skip file I/O
        return
    with open(f"{REF_DIR}/symptom_precaution.csv", encoding="utf-8") as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=",")
        for row in csv_reader:
            if not row:
                continue
            precautionDictionary[row[0]] = row[1:5]


def getInfo():
    print("Please enter your name")
    print(translate("Please enter your name"), end="->")
    name = safe_input("")
    print("hello", name if name else "there")


@functools.lru_cache(maxsize=256)
def _compile_pattern(inp: str):
    """Cache compiled regex objects so the same pattern is never compiled twice."""
    return re.compile(inp)


def check_pattern(dis_list, inp):
    """Returns (1, [matches]) if `inp` matches any disease-column name as a
    regex, otherwise (0, []).  (Original bug: fell through to
    `return ptr, item`, which raised NameError when nothing matched because
    `item` was never assigned.)

    The compiled pattern is cached via lru_cache to avoid recompiling the same
    expression on repeated calls within the same session.
    """
    try:
        regexp = _compile_pattern(inp)
    except re.error:
        return 0, []
    pred_list = [item for item in dis_list if regexp.search(item)]
    return (1, pred_list) if pred_list else (0, [])


def sec_predict(symptoms_exp):
    """Run secondary prediction using the pre-trained `sec_clf`.

    Performance fix: the classifier is trained ONCE at module load (see
    `sec_clf` above) and reused here, eliminating a full train_test_split +
    DecisionTreeClassifier.fit() on every query. The top-level `symptoms_dict`
    is also reused instead of being rebuilt each call.
    """
    input_vector = np.zeros(len(symptoms_dict))
    for item in symptoms_exp:
        if item in symptoms_dict:
            input_vector[symptoms_dict[item]] = 1

    input_df = pd.DataFrame([input_vector], columns=list(symptoms_dict.keys()))
    return sec_clf.predict(input_df)


def print_disease(node):
    """Return the single most-likely disease at a leaf node.

    Bug fix: the original used .nonzero() which returned ALL classes that had
    even 1 training sample at the leaf, causing irrelevant diseases (and their
    symptoms) to be shown. argmax picks the class with the most samples.
    """
    node = node[0]                          # shape: (n_classes,)
    best_idx = int(np.argmax(node))         # index of the dominant class
    return le.inverse_transform([best_idx]) # 1-element array, e.g. ["Arthritis"]


def tree_to_code(tree, feature_names):
    tree_ = tree.tree_
    feature_name = [
        feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!"
        for i in tree_.feature
    ]

    chk_dis = ",".join(feature_names).split(",")
    symptoms_present = []

    while True:
        print("Enter the symptom you are experiencing")
        print(translate("Enter the symptom you are experiencing"), end="->")
        disease_input = safe_input("")
        if disease_input == "":
            print("No input detected, stopping.")
            return
        conf, cnf_dis = check_pattern(chk_dis, disease_input)
        if conf == 1:
            print("searches related to input: ")
            for num, it in enumerate(cnf_dis):
                print(num, ")", it)
            if num != 0:
                print(f"Select the one you meant (0 - {num}): ", end="")
                raw = safe_input("")
                conf_inp = int(raw) if raw.strip().isdigit() else 0
            else:
                conf_inp = 0
            disease_input = cnf_dis[conf_inp]
            break
        else:
            print("Enter valid symptom.")
            print(translate("Enter valid symptom."))

    while True:
        raw_days = safe_input("Okay. From how many days ? : ")
        try:
            num_days = int(raw_days)
            break
        except ValueError:
            if raw_days == "":
                num_days = 1
                break
            print("Enter number of days.")

    def recurse(node, depth):
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_name[node]
            threshold = tree_.threshold[node]
            val = 1 if name == disease_input else 0
            if val <= threshold:
                recurse(tree_.children_left[node], depth + 1)
            else:
                symptoms_present.append(name)
                recurse(tree_.children_right[node], depth + 1)
        else:
            present_disease = print_disease(tree_.value[node])
            disease_name = present_disease[0]   # always a single string now
            red_cols = reduced_data.columns

            # Symptoms associated with the predicted disease.
            # Use scalar lookup (returns a Series) so we always get the right row.
            disease_row = reduced_data.loc[disease_name]
            symptoms_given = red_cols[disease_row.values.nonzero()]

            print("Are you experiencing any ")
            print(translate("Are you experiencing any "))

            # Pre-seed with the symptom the user already confirmed, then skip it
            # in follow-up questions so only *new* relevant symptoms are asked.
            symptoms_exp = [disease_input] if disease_input in symptoms_dict else []

            for syms in list(symptoms_given):
                if syms == disease_input:   # already confirmed — skip
                    continue
                print(syms, "? : ", end="")
                while True:
                    inp = safe_input("")
                    if inp in ("yes", "no"):
                        break
                    elif inp == "":
                        inp = "no"
                        break
                    else:
                        print("provide proper answers i.e. (yes/no) : ")
                if inp == "yes":
                    symptoms_exp.append(syms)

            second_prediction = sec_predict(symptoms_exp)
            calc_condition(symptoms_exp, num_days)

            if disease_name == second_prediction[0]:
                print("You may have ", disease_name)
                print(description_list.get(disease_name, "No description available."))
            else:
                print("You may have ", disease_name, "or ", second_prediction[0])
                print(description_list.get(disease_name, "No description available."))
                print(description_list.get(second_prediction[0], "No description available."))

            precution_list = precautionDictionary.get(disease_name, [])
            print("Take following measures : ")
            for i, j in enumerate(precution_list):
                print(i + 1, ")", j)

            if len(symptoms_given) > 0:
                confidence_level = (1.0 * len(symptoms_present)) / len(symptoms_given)
                print("confidence level is " + str(confidence_level))

    recurse(0, 1)


if __name__ == "__main__":
    getSeverityDict()
    getDescription()
    getprecautionDict()
    getInfo()
    tree_to_code(clf, cols)

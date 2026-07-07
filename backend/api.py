"""
FastAPI + Uvicorn web server for the Symptom Checker chatbot.

Start with (from the backend/ directory):
    uvicorn api:app --reload --port 8000

The Next.js frontend talks to this server at http://localhost:8000/api/...
"""

import uuid
from typing import List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
from sklearn.tree import _tree

# ── Import ML objects from chatbot (data loads + models train at import) ─────
from chatbot import (
    clf,
    cols,
    reduced_data,
    le,
    symptoms_dict,
    sec_clf,
    description_list,
    precautionDictionary,
    severityDictionary,
    getSeverityDict,
    getDescription,
    getprecautionDict,
    check_pattern,
    sec_predict,
    print_disease,
)

# Ensure reference dicts are populated (idempotent)
getSeverityDict()
getDescription()
getprecautionDict()

# ── Symptom list for dropdown ────────────────────────────────────────────────

symptoms_list = sorted(cols, key=lambda s: s.replace("_", " "))


def format_symptom(name: str) -> str:
    return name.replace("_", " ").title()


# ── Candidate-disease relevance engine ────────────────────────────────────────

# Keywords that indicate a symptom is related to the same body area as common
# symptom groups. Used to prioritise questions that feel "on-topic" to the user.
_BODY_KEYWORDS: dict = {
    "joint":     {"joint", "knee", "hip", "neck", "swelling", "stiff", "movement", "muscle"},
    "abdominal": {"abdominal", "stomach", "nausea", "vomiting", "diarrhoea", "acidity"},
    "skin":      {"rash", "skin", "itching", "blister", "patches", "nails"},
    "head":      {"headache", "dizziness", "sensorium", "vision", "watering_from_eyes"},
    "chest":     {"chest", "breathlessness", "cough", "phlegm", "sputum"},
    "urinary":   {"urine", "micturition", "bladder"},
}


def _disease_body_score(disease_name: str, primary_keywords: set,
                        exclude_symptom: str = "") -> int:
    """Return how many symptoms of *disease_name* match *primary_keywords*,
    optionally excluding *exclude_symptom* from the count."""
    row = reduced_data.loc[disease_name]
    disease_symptoms = reduced_data.columns[row.values.nonzero()[0]]
    return sum(1 for s in disease_symptoms
               if s != exclude_symptom and any(kw in s for kw in primary_keywords))


def get_candidate_symptoms(confirmed_symptom: str, max_symptoms: int = 15):
    """
    Find all diseases that have *confirmed_symptom* in the training data,
    collect the union of symptoms across those diseases, and return the
    symptoms sorted so that questions the user is most likely to consider
    "related" come first.

    Relevance is determined by:
      1. Identifying which body system(s) the confirmed symptom belongs to.
      2. Scoring each candidate disease by how many of its symptoms belong
         to the same body system.
      3. Sorting candidate symptoms by the combined body-score of every
         disease they appear in (highest → most related).
    """
    candidates = reduced_data.index[reduced_data[confirmed_symptom] == 1]

    # Find which body-system keywords match the confirmed symptom
    primary_keywords: set = set()
    for kw_set in _BODY_KEYWORDS.values():
        if any(kw in confirmed_symptom for kw in kw_set):
            primary_keywords.update(kw_set)
    # If no keyword matched, default to this symptom's own substrings
    if not primary_keywords:
        primary_keywords = set(confirmed_symptom.split("_"))

    # Score each candidate disease for body-system relevance
    disease_relevance: dict = {}
    for disease in candidates:
        disease_relevance[disease] = _disease_body_score(
            disease, primary_keywords, exclude_symptom=confirmed_symptom
        )

    # Collect all symptoms (minus the confirmed one) with their source diseases
    symptom_sources: dict = {}   # symptom → list of relevance scores
    for disease in candidates:
        row = reduced_data.loc[disease]
        disease_symptoms = set(reduced_data.columns[row.values.nonzero()[0]]) - {confirmed_symptom}
        for s in disease_symptoms:
            symptom_sources.setdefault(s, []).append(disease_relevance[disease])

    # Score each symptom by summing relevance of all diseases it appears in
    symptom_scores = {s: sum(scores) for s, scores in symptom_sources.items()}

    # Sort by relevance score descending, then by rarity ascending as tiebreaker
    sorted_symptoms = sorted(
        symptom_scores.items(),
        key=lambda x: (-x[1], len(symptom_sources[x[0]])),
    )

    return [s for s, _ in sorted_symptoms[:max_symptoms]]


def run_tree_traversal(confirmed_symptoms: list):
    """
    Walk the decision tree with ALL *confirmed_symptoms* set to 1
    and everything else set to 0. Returns:
        (disease_name, remaining_symptoms_to_ask, symptoms_present_in_tree)
    """
    tree_ = clf.tree_
    feature_name = [
        cols[i] if i != _tree.TREE_UNDEFINED else "undefined!"
        for i in tree_.feature
    ]

    symptoms_present: list = []
    node = 0
    while tree_.feature[node] != _tree.TREE_UNDEFINED:
        name = feature_name[node]
        threshold = tree_.threshold[node]
        val = 1 if name in confirmed_symptoms else 0
        if val <= threshold:
            node = int(tree_.children_left[node])
        else:
            symptoms_present.append(name)
            node = int(tree_.children_right[node])

    disease_name = print_disease(tree_.value[node])[0]
    disease_row = reduced_data.loc[disease_name]
    red_cols = reduced_data.columns
    symptoms_given = [
        s for s in red_cols[disease_row.values.nonzero()[0]]
        if s not in confirmed_symptoms
    ]
    return disease_name, symptoms_given, symptoms_present


def assess_severity(symptoms_exp: list, days: int) -> dict:
    if not symptoms_exp:
        return {"level": "unknown", "score": 0,
                "message": "Not enough information to assess severity."}
    total = sum(severityDictionary.get(item, 0) for item in symptoms_exp)
    score = round((total * days) / (len(symptoms_exp) + 1), 2)
    if score > 13:
        return {"level": "high", "score": score,
                "message": "You should consult a doctor soon."}
    return {"level": "moderate", "score": score,
            "message": "It might not be severe, but take precautions."}


# ── Session store ─────────────────────────────────────────────────────────────

sessions: dict = {}


def new_session() -> dict:
    return {
        "state": "waiting_name",
        "name": None,
        "disease_input": None,
        "num_days": None,
        "candidate_symptoms": [],
        "candidate_idx": 0,
        "symptoms_exp": [],
        "present_disease": None,
    }


# ── Pydantic models ───────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    session_id: str
    type: str                           # message | options | yesno | result | error
    messages: List[str]
    options: Optional[List[str]] = None
    result: Optional[dict] = None


def respond(sid: str, type_: str, messages: list,
            options=None, result=None) -> ChatResponse:
    return ChatResponse(session_id=sid, type=type_,
                        messages=messages, options=options, result=result)


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(title="Symptom Checker API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/symptoms")
def get_symptoms():
    """Return the full list of known symptoms for the frontend dropdown."""
    return {
        "symptoms": [
            {"key": s, "label": format_symptom(s)} for s in symptoms_list
        ],
    }


@app.get("/api/session", response_model=ChatResponse)
def create_session():
    """Create a new chat session and return the opening messages."""
    sid = str(uuid.uuid4())
    sessions[sid] = new_session()
    return ChatResponse(
        session_id=sid,
        type="message",
        messages=[
            "Welcome to the AI Symptom Checker!",
            "I use a machine-learning decision tree to help identify possible conditions.",
            "Let's start — what is your name?",
        ],
    )


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    sid = req.session_id
    user_msg = req.message.strip()

    if sid not in sessions:
        return respond(sid, "error", ["Session not found. Please start a new consultation."])

    session = sessions[sid]
    state = session["state"]

    # ── Name ──────────────────────────────────────────────────────────────────
    if state == "waiting_name":
        name = user_msg or "there"
        session["name"] = name
        session["state"] = "waiting_symptom"
        return respond(sid, "message", [
            f"Hello, {name}!",
            "Please select the main symptom you are experiencing from the dropdown below.",
        ])

    # ── Symptom input (from dropdown) ─────────────────────────────────────────
    if state == "waiting_symptom":
        symptom = user_msg.strip().lower().replace(" ", "_")

        if symptom not in cols:
            # Try fuzzy match as fallback
            conf, cnf_dis = check_pattern(list(cols), symptom)
            if conf and len(cnf_dis) == 1:
                symptom = cnf_dis[0]
            elif conf and len(cnf_dis) > 1:
                session["cnf_dis"] = cnf_dis
                session["state"] = "waiting_symptom_selection"
                return respond(sid, "options", [
                    "Please select the symptom you meant from the options:",
                ], options=cnf_dis)
            else:
                return respond(sid, "message", [
                    f"'{user_msg}' is not a known symptom.",
                    "Please select from the dropdown list."
                ])

        session["disease_input"] = symptom
        session["state"] = "waiting_days"
        return respond(sid, "message", [
            f"Symptom confirmed: {format_symptom(symptom)}",
            "How many days have you been experiencing this symptom?",
        ])

    # ── Symptom selection (fallback for fuzzy matches) ────────────────────────
    if state == "waiting_symptom_selection":
        cnf_dis = session["cnf_dis"]

        if user_msg.isdigit() and 0 <= int(user_msg) < len(cnf_dis):
            chosen = cnf_dis[int(user_msg)]
        elif user_msg in cnf_dis:
            chosen = user_msg
        else:
            return respond(sid, "options", [
                f"Please select one of the options (0-{len(cnf_dis)-1}).",
            ], options=cnf_dis)

        session["disease_input"] = chosen
        session["state"] = "waiting_days"
        return respond(sid, "message", [
            f"Symptom confirmed: {format_symptom(chosen)}",
            "How many days have you been experiencing this symptom?",
        ])

    # ── Days ──────────────────────────────────────────────────────────────────
    if state == "waiting_days":
        try:
            num_days = int(user_msg)
            if num_days <= 0:
                raise ValueError
        except ValueError:
            return respond(sid, "message",
                           ["Please enter a valid number of days (e.g. 3)."])

        session["num_days"] = num_days
        session["symptoms_exp"] = [session["disease_input"]]

        # Find relevant candidate symptoms to ask about
        candidate_symptoms = get_candidate_symptoms(session["disease_input"])
        session["candidate_symptoms"] = candidate_symptoms
        session["candidate_idx"] = 0

        if not candidate_symptoms:
            return _finalize(sid)

        session["state"] = "waiting_secondary"

        symptom_label = format_symptom(candidate_symptoms[0])
        num_remaining = len(candidate_symptoms)
        return respond(sid, "yesno", [
            f"I'll ask about {num_remaining} related symptoms to narrow down the condition.",
            f"Are you also experiencing: {symptom_label}?",
        ])

    # ── Secondary symptoms (only relevant symptoms from candidate diseases) ───
    if state == "waiting_secondary":
        answer = user_msg.lower()
        if answer not in ("yes", "no", "y", "n"):
            current = session["candidate_symptoms"][session["candidate_idx"]]
            return respond(sid, "yesno",
                           [f"Please answer Yes or No. Are you experiencing {format_symptom(current)}?"])

        if answer in ("yes", "y"):
            session["symptoms_exp"].append(session["candidate_symptoms"][session["candidate_idx"]])

        session["candidate_idx"] += 1

        if session["candidate_idx"] < len(session["candidate_symptoms"]):
            nxt = session["candidate_symptoms"][session["candidate_idx"]]
            return respond(sid, "yesno",
                           [f"Are you also experiencing: {format_symptom(nxt)}?"])

        return _finalize(sid)

    # ── Done ──────────────────────────────────────────────────────────────────
    if state == "done":
        return respond(sid, "message", [
            "Your consultation is complete.",
            "Click New Consultation to start again.",
        ])

    return respond(sid, "error", ["Unexpected session state. Please refresh."])


def _finalize(sid: str) -> ChatResponse:
    """Compute prediction and build the final result response."""
    session = sessions[sid]
    session["state"] = "done"

    symptoms_exp = session["symptoms_exp"]
    num_days = session["num_days"]
    disease_input = session["disease_input"]

    # Use the tree with ALL confirmed symptoms for the final prediction
    disease_name, _, symptoms_present_in_tree = run_tree_traversal(symptoms_exp)

    # Fallback: if tree traversal didn't find a good match,
    # use the secondary classifier directly
    second_arr = sec_predict(symptoms_exp)
    second_disease: str = second_arr[0] if second_arr is not None else disease_name

    # If tree prediction differs from secondary, prefer secondary
    # (more reliable with multiple symptoms)
    if disease_name != second_disease and len(symptoms_exp) > 1:
        disease_name = second_disease

    severity = assess_severity(symptoms_exp, num_days)
    precautions = [p for p in precautionDictionary.get(disease_name, []) if p]

    # Confidence based on how many of the candidate symptoms were confirmed
    n_candidates = max(len(session["candidate_symptoms"]), 1)
    n_confirmed = len(symptoms_exp) - 1  # exclude initial symptom
    confidence = round(min(n_confirmed / n_candidates, 1.0), 2)

    result = {
        "primary_disease": disease_name,
        "primary_description": description_list.get(
            disease_name, "No description available."
        ),
        "second_disease": second_disease if second_disease != disease_name else None,
        "second_description": (
            description_list.get(second_disease, "")
            if second_disease != disease_name else None
        ),
        "precautions": precautions,
        "severity": severity,
        "confidence": confidence,
        "symptoms_confirmed": symptoms_exp,
        "days": num_days,
    }

    return ChatResponse(
        session_id=sid,
        type="result",
        messages=["Here is your diagnosis summary based on your symptoms:"],
        result=result,
    )

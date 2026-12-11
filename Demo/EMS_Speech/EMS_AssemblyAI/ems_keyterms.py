"""
EMS vocabulary sent to AssemblyAI as `keyterms_prompt` to bias recognition
towards field-care terms on top of Medical Mode.

AssemblyAI limits: at most 100 terms per session, each at most 50 characters
(longer terms are ignored, more than 100 is an error). Their guidance: use the
exact spelling/capitalisation you want back and avoid common English words.
Keyterms are included in the price for the STT-3.7 realtime models.
"""

EMS_KEYTERMS = [
    # Medications
    "epinephrine", "epi", "amiodarone", "lidocaine", "adenosine", "atropine",
    "naloxone", "Narcan", "nitroglycerin", "albuterol", "DuoNeb", "ipratropium",
    "diltiazem", "ondansetron", "Zofran", "fentanyl", "ketamine", "midazolam",
    "Versed", "lorazepam", "Ativan", "diphenhydramine", "Benadryl",
    "methylprednisolone", "Solu-Medrol", "dextrose", "D10", "glucagon",
    "magnesium sulfate", "sodium bicarbonate", "calcium chloride",
    "tranexamic acid", "TXA", "normal saline", "lactated Ringer's",
    # Airway, breathing, equipment
    "BVM", "bag-valve mask", "non-rebreather", "NRB", "nasal cannula",
    "King airway", "i-gel", "OPA", "NPA", "endotracheal tube", "intubation",
    "CPAP", "capnography", "EtCO2", "SpO2", "suction",
    # Circulation, cardiac arrest
    "AED", "defibrillation", "cardioversion", "transcutaneous pacing", "LUCAS",
    "compressions", "ROSC", "V-fib", "ventricular fibrillation", "V-tach",
    "PEA", "asystole", "sinus rhythm", "STEMI", "12-lead", "IV access",
    "intraosseous", "IO", "tourniquet", "C-collar",
    # Assessment findings
    "apneic", "pulseless", "agonal respirations", "diaphoretic", "cyanotic",
    "unresponsive", "GCS", "AVPU", "tachycardic", "bradycardic", "hypotensive",
    "hypoglycemia", "anaphylaxis", "syncope", "seizure", "postictal",
    "pupils", "blood glucose", "systolic",
]

MAX_KEYTERMS = 100
MAX_KEYTERM_CHARS = 50


def keyterms():
    """The keyterm list, de-duplicated and trimmed to AssemblyAI's limits."""
    seen = set()
    terms = []
    for term in EMS_KEYTERMS:
        term = term.strip()
        if term and len(term) <= MAX_KEYTERM_CHARS and term.lower() not in seen:
            seen.add(term.lower())
            terms.append(term)
    return terms[:MAX_KEYTERMS]

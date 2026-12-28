"""Client for the authors' evaluation.run serve process, on localhost."""
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[2] / "vendor" / "decision-assistants"
_slots = threading.BoundedSemaphore(32)


def paper_case(row, *, train):
    if str(REFERENCE) not in sys.path:
        sys.path.insert(0, str(REFERENCE))
    from evaluation.cases import case_from_parquet, freeze_case

    case = case_from_parquet(row, row["domain"])
    if train and row["domain"] == "science":
        del case["option_permutations"]
        case = freeze_case(case, seed=0)
    return case


def paper_score(url, case, forecast, *, train, retries=1):
    payload = json.dumps(dict(case=case, forecast=forecast, train=train)).encode()
    endpoint = url.rstrip("/") + "/evaluate/direct_mapping"
    last_err = None
    for attempt in range(max(1, retries)):
        request = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with _slots, urllib.request.urlopen(request, timeout=1800) as response:
                return json.load(response)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(20.0, 2.0 * (attempt + 1)))
    raise last_err


def score_evaluation(url, row, record):
    """Keep the original forecast fixed across reader retries."""
    from decision_assistant.evaluation.ror_evaluator import parse_and_score_reader_reply

    record = {k: v for k, v in record.items() if k != "reader_error"}
    case = paper_case(row, train=False)
    try:
        result = paper_score(url, case, record["forecast"], train=False, retries=3)
    except (OSError, ValueError) as exc:
        return {**record, "reader_valid": False, "reader_error": str(exc)}
    details, ok = parse_and_score_reader_reply(result["response"], case["dimensions"])
    if not ok:
        raise ValueError("Reference reader output could not be converted to local diagnostics")
    return {**record, **details, "reader_valid": True, "reader_response": result["response"],
            "mean_brier_skill": result["metrics"]["brier_skill"],
            "mean_top1": result["metrics"]["top_1_accuracy"]}

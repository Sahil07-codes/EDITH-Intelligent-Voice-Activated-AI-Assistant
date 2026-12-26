"""EDITH speaker matching and conservative, duration-specific calibration.

All scores are cosine similarities, not probabilities. Negative calibration
examples are used in memory only. The resulting profile contains owner
templates and aggregate statistics; no recorded audio or other voice vectors.
"""
import math
from statistics import mean

DEFAULT_THRESHOLD = 0.72
MIN_FRAMES = 60
SHORT_LIMIT = 200
BANDS = ("short", "long")
MARGIN = 0.04


def unit_vector(v):
    if not isinstance(v, list) or not v or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in v):
        return None
    norm = math.sqrt(sum(x*x for x in v))
    return [x/norm for x in v] if norm > 0 and math.isfinite(norm) else None


def cosine(a, b):
    if len(a) != len(b) or not a:
        return -1.0
    try:
        den = math.sqrt(sum(x*x for x in a) * sum(x*x for x in b))
        v = sum(x*y for x, y in zip(a,b))/den if den else -1
        return max(-1.0, min(1.0, v)) if math.isfinite(v) else -1
    except (TypeError, ValueError, OverflowError):
        return -1.0


def band_for(frames):
    if not isinstance(frames, int) or frames < MIN_FRAMES:
        return None
    return "short" if frames < SHORT_LIMIT else "long"


def centroid(vectors):
    return unit_vector([mean(coords) for coords in zip(*vectors)])


def template_score(vector, templates):
    """Top-two mean avoids acceptance based on one anomalous template."""
    scores = sorted((cosine(vector, v) for v in templates), reverse=True)
    return mean(scores[:2]) if len(scores) >= 2 else -1.0


def choose_threshold(genuine, negatives):
    """Fit on held-out samples, keeping a margin above observed non-owner scores.

    When no non-owner examples exist, retain the conservative legacy threshold.
    If samples overlap, favor rejection and flag the calibration. No score is a
    security guarantee, even on separated samples.
    """
    if len(genuine) < 2:
        raise ValueError("Need at least two new owner validation utterances per duration.")
    low = min(genuine)
    if len(negatives) < 2:
        threshold = DEFAULT_THRESHOLD
        mode = "owner_only"
    else:
        high = max(negatives)
        if low - high >= 2*MARGIN:
            threshold = (low + high)/2
            mode = "separated"
        else:
            threshold = max(DEFAULT_THRESHOLD, high + MARGIN)
            mode = "overlap"
    threshold = max(0.01, min(1.0, threshold))
    # Round the stored threshold upward; if genuine/negative overlap persists,
    # the runtime's strict greater-than check on this band still favors rejection.
    threshold = min(1.0, math.ceil(threshold*10000)/10000)
    return threshold, {
        "mode":mode,
        "owner_min":round(low, 3),
        "owner_max":round(max(genuine), 3),
        "other_max":round(max(negatives),3) if negatives else None,
        "owner_test_count":len(genuine),
        "owner_pass_count":sum(s > threshold for s in genuine),
        "other_test_count":len(negatives),
        "other_reject_count":sum(s <= threshold for s in negatives),
    }


def clean_vectors(vectors, dim=None):
    out = []
    if not isinstance(vectors, list):
        raise ValueError("Expected a list of speaker vectors")
    for raw in vectors:
        v = unit_vector(raw)
        if v is None or (dim is not None and len(v) != dim):
            raise ValueError("Invalid speaker vector")
        if dim is None:
            dim = len(v)
        out.append(v)
    return out


def build_profile(references, tests, others):
    """Create independently calibrated short and long profiles."""
    all_refs = clean_vectors(references["short"] + references["long"])
    if len(references["short"]) < 3 or len(references["long"]) < 3:
        raise ValueError("Need at least three owner references per duration.")
    dim = len(all_refs[0])
    refs, thresholds, stats = {}, {}, {}
    for band in BANDS:
        refs[band] = clean_vectors(references[band], dim)
        genuine = [template_score(v, refs[band]) for v in clean_vectors(tests[band],dim)]
        negatives = [template_score(v, refs[band]) for v in clean_vectors(others.get(band,[]),dim)]
        thresholds[band], stats[band] = choose_threshold(genuine, negatives)
    emb = centroid(all_refs)
    if emb is None:
        raise ValueError("Enrollment did not produce a usable profile")
    return {"schema_version":2, "embedding":emb, "threshold":DEFAULT_THRESHOLD,
            "references":refs,"thresholds":thresholds,"calibration":stats}


def validate_profile(profile):
    if not isinstance(profile, dict):
        raise ValueError("Invalid voice profile")
    emb = unit_vector(profile.get("embedding"))
    if emb is None:
        raise ValueError("Invalid enrolled voice vector. Re-enroll.")
    p = dict(profile)
    p["embedding"] = emb
    if p.get("schema_version") == 2:
        refs, thresholds, stats = p.get("references"), p.get("thresholds"), p.get("calibration")
        if not all(isinstance(item, dict) for item in (refs, thresholds, stats)):
            raise ValueError("Incomplete calibrated profile. Re-enroll.")
        clean_refs, clean_thresholds = {}, {}
        for band in BANDS:
            clean_refs[band] = clean_vectors(refs.get(band), len(emb))
            if len(clean_refs[band]) < 3:
                raise ValueError("Missing speaker references. Re-enroll.")
            threshold = float(thresholds[band])
            if not math.isfinite(threshold) or not 0 < threshold <= 1:
                raise ValueError("Invalid calibrated threshold")
            if stats.get(band,{}).get("mode") not in ("separated","owner_only","overlap"):
                raise ValueError("Invalid calibration mode")
            clean_thresholds[band] = threshold
        p["references"], p["thresholds"] = clean_refs, clean_thresholds
    else:
        # A previous quick-fix threshold could have been edited by hand. Do
        # not silently carry an unvalidated lower threshold into EDITH.
        threshold = float(p.get("threshold", DEFAULT_THRESHOLD))
        if not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("Invalid voice threshold")
        p["threshold"] = max(DEFAULT_THRESHOLD, threshold)
    return p


def match(result, profile):
    frames = result.get("spk_frames")
    vector = unit_vector(result.get("spk"))
    band = band_for(frames)
    calibrated = profile.get("schema_version") == 2
    threshold = (profile["thresholds"].get(band,DEFAULT_THRESHOLD) if calibrated
                 else profile.get("threshold",DEFAULT_THRESHOLD))
    mode = profile["calibration"].get(band,{}).get("mode","insufficient") if calibrated else "legacy"
    info = {"score":None, "threshold":threshold, "frames":frames, "band":band, "calibration":mode,
            "accepted":False, "near":False, "decision":"No usable speaker vector"}
    if vector is None or len(vector)!=len(profile["embedding"]):
        return info
    if calibrated and band is None:
        info["decision"] = "Too little speech for calibrated verification"
        return info
    score = template_score(vector,profile["references"][band]) if calibrated else cosine(vector,profile["embedding"])
    # Strict threshold comparison also rejects ties on overlapping calibration.
    info.update(score=round(score,3), accepted=score>threshold,
                near=abs(score-threshold)<=MARGIN)
    info["decision"] = "Voice matched" if info["accepted"] else "Voice did not match enrollment"
    if info["near"] and not info["accepted"]:
        info["decision"] = "Uncertain voice match"
    return info

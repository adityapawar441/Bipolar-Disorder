"""Apply the Standard imaging release criteria to frozen development and HTTP replay reports."""

import argparse
import hashlib
import json
from pathlib import Path


ROLES = ("incumbent", "candidate")


def load(path):
    return json.loads(path.read_bytes())


def counts(metrics, cases, controls):
    """Validate patient accounting, including participants without an accepted scan."""
    tp, tn, fp, fn = (metrics["confusion"][key] for key in ("tp", "tn", "fp", "fn"))
    rejected, correct = metrics["rejected"], metrics["correct"]
    total = metrics.get("total", metrics.get("test_subjects"))
    missed_cases, missed_controls = cases - tp - fn, controls - tn - fp
    if (any(type(v) is not int or v < 0 for v in (tp, tn, fp, fn, total, rejected, correct))
            or min(missed_cases, missed_controls) < 0 or total != cases + controls
            or rejected != missed_cases + missed_controls or correct != tp + tn
            or metrics.get("rejected_bipolar", missed_cases) != missed_cases
            or metrics.get("rejected_control", missed_controls) != missed_controls):
        raise ValueError("Confusion matrix, rejections or denominators do not match the frozen cohort.")
    balance = round((tp / cases + tn / controls) / 2, 4)
    if balance != metrics["balanced_accuracy"] or round(correct / total, 4) != metrics["accuracy"]:
        raise ValueError("Published accuracy differs from patient counts.")
    return dict(total=total, correct=correct, tp=tp, tn=tn, fp=fp, fn=fn, rejected=rejected,
                balanced_accuracy=balance)


def compare(artifacts, development, ucla, tcp, grmpy=None):
    digests = [hashlib.sha256(path.read_bytes()).hexdigest() for path in artifacts]
    dev = load(development)
    if digests != [dev["base_artifact_sha256"], dev["candidate_sha256"]]:
        raise ValueError("The development report was generated for different artifact bytes.")
    if dev["development_patients"] != 130:
        raise ValueError("Expected 130 patient-level development validation predictions.")
    reports = {"ucla": list(map(load, ucla)), "tcp": list(map(load, tcp))}
    cohort_sizes = {"ucla": (12, 32), "tcp": (18, 18)}
    for report in reports["tcp"]:
        if (report["study"], report["release"], report["cohort"]) != (
                "OpenNeuro ds005237", "1.1.3", {"bipolar": 18, "control": 18}):
            raise ValueError("Unexpected external TCP cohort.")
    required = "prospective_rule" in dev or "additional_training" in dev
    if required and grmpy is None:
        raise ValueError("The prespecified expansion trial requires a paired GRMPY replay.")
    if grmpy is not None:
        from data.verify_grmpy_imaging import SELECTION_SHA256
        reports["grmpy"] = list(map(load, grmpy))
        for report in reports["grmpy"]:
            if report["selection_sha256"] != SELECTION_SHA256 or report["cohort"] != {"bipolar": 9, "control": 9}:
                raise ValueError("The GRMPY reports must use the frozen adult cohort.")
        cohort_sizes["grmpy"] = (9, 9)
    for cohort, pair in reports.items():
        if [row["model_sha256"] for row in pair] != digests:
            raise ValueError(f"{cohort} reports do not match the incumbent and candidate artifacts in that order.")

    result = {"operating_point": "standard", "artifact_sha256": dict(zip(ROLES, digests)),
              "release_rule": dev["release_rule"], "modalities": {}}
    if required:
        result["prospective_rule"] = dev["prospective_rule"]
    for modality, primary in (("image", "png"), ("volume", "volume")):
        training = dev["modalities"][modality]
        development_counts = {role: counts(training[f"development_{role}"], 37, 93) for role in ROLES}
        left, right = development_counts.values()
        # Compare class rates before rounding; both models see identical case/control counts.
        gates = {"development_correct_increased": right["correct"] > left["correct"],
                 "development_balanced_accuracy_preserved": 93 * right["tp"] + 37 * right["tn"]
                                                           >= 93 * left["tp"] + 37 * left["tn"]}
        measured = {"development": development_counts}
        for cohort, pair in reports.items():
            formats = {primary: primary}
            if modality == "image":
                formats["jpeg85"] = "jpeg" if cohort == "ucla" else "jpeg85"
                if cohort == "ucla" and any("jpeg_quality_60" in row["standard"] for row in pair):
                    formats["jpeg60"] = "jpeg_quality_60"
            measured[cohort] = {
                name: {role: counts(row["standard"][key], *cohort_sizes[cohort]) for role, row in zip(ROLES, pair)}
                for name, key in formats.items()
            }

        def delta(cohort, key):
            pair = measured[cohort][primary]
            return pair["candidate"][key] - pair["incumbent"][key]

        ucla_delta, tcp_delta = delta("ucla", "correct"), delta("tcp", "correct")
        gates.update(ucla_correct_preserved=ucla_delta >= 0, tcp_correct_preserved=tcp_delta >= 0,
                     ucla_or_tcp_correct_increased=max(ucla_delta, tcp_delta) > 0,
                     ucla_plus_tcp_bipolar_detected_preserved=delta("ucla", "tp") + delta("tcp", "tp") >= 0)
        if grmpy is not None:
            gates.update(grmpy_correct_preserved=delta("grmpy", "correct") >= 0,
                         grmpy_bipolar_detected_preserved=delta("grmpy", "tp") >= 0)
        result["modalities"][modality] = {"primary_format": primary, "candidate": training["candidate"],
                                         "counts": measured, "gates": gates,
                                         "eligible_for_release": all(gates.values())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, help_text in (("--artifacts", "Frozen weight files"), ("--ucla", "UCLA --mode both HTTP replay reports"),
                            ("--tcp", "TCP HTTP replay reports")):
        parser.add_argument(flag, nargs=2, type=Path, required=True, metavar=("INCUMBENT", "CANDIDATE"),
                            help=help_text + ", incumbent first.")
    parser.add_argument("--development", type=Path, required=True, help="Development report from accuracy_protocol.")
    parser.add_argument("--grmpy", type=Path, nargs=2, metavar=("INCUMBENT", "CANDIDATE"),
                        help="GRMPY HTTP replay reports, incumbent first. Required for the Araba expansion trial.")
    parser.add_argument("--output", type=Path, help="Write aggregate comparison JSON here. Default is stdout.")
    args = parser.parse_args()
    inputs = [*args.artifacts, args.development, *args.ucla, *args.tcp, *(args.grmpy or [])]
    if args.output and args.output.resolve() in {p.resolve() for p in inputs}:
        parser.error("--output must point to a separate file from every input")
    result = compare(args.artifacts, args.development, args.ucla, args.tcp, args.grmpy)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)


if __name__ == "__main__":
    main()

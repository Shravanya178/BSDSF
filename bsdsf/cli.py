"""Command-line interface: python -m bsdsf <command> ...

  template        write an empty input template (CSV header) for the configured instrument
  prepare         convert a raw form export into the tidy schema (drops identifiers)
  validate        check a tidy input file against the schema
  run             full pipeline (empirical + framework + qualitative first pass + figures)
  report          Markdown decision-support record for one respondent
  review-packet   blinded expert-review packet from a framework run
  review-analyse  analyse completed expert rating sheets
  synthetic       write a SYNTHETIC demonstration dataset
  ikb-export      export the IKB to CSV for appendices
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bsdsf", description="Behavioural Sustainability Decision Support Framework")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("template"); p.add_argument("--out", required=True); p.add_argument("--config")
    p = sub.add_parser("prepare"); p.add_argument("--export", required=True); p.add_argument("--out", required=True); p.add_argument("--config")
    p = sub.add_parser("validate"); p.add_argument("--data", required=True); p.add_argument("--config")
    p = sub.add_parser("run")
    p.add_argument("--data", required=True); p.add_argument("--out", required=True); p.add_argument("--config")
    p.add_argument("--ikb", help="alternative interventions.yaml"); p.add_argument("--calibration", help="frozen calibration.json to apply")
    p.add_argument("--group-col", help="column defining groups to describe and compare (pre-specify it)")
    p.add_argument("--cluster-col", help="column for cluster-robust SEs in domain models (e.g. institution)")
    p.add_argument("--no-r", action="store_true", help="skip the R lavaan WLSMV CFA")
    p.add_argument("--no-sensitivity", action="store_true"); p.add_argument("--no-figures", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("--records", required=True); p.add_argument("--id", required=True); p.add_argument("--out", required=True)
    p.add_argument("--mode", default="C_context_enriched", choices=["A_score_only", "B_context_filtered", "C_context_enriched"])
    p = sub.add_parser("review-packet"); p.add_argument("--framework", required=True); p.add_argument("--out", required=True)
    p.add_argument("--n-cases", type=int, default=30); p.add_argument("--per-stratum", type=int, default=10)
    p = sub.add_parser("review-analyse"); p.add_argument("--ratings", nargs="+", required=True)
    p.add_argument("--key", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("synthetic"); p.add_argument("--out", required=True)
    p.add_argument("-n", type=int, default=300); p.add_argument("--seed", type=int, default=12345)
    p = sub.add_parser("ikb-export"); p.add_argument("--out", required=True); p.add_argument("--ikb")
    a = ap.parse_args(argv)

    from .io import load_config
    if a.cmd == "template":
        from .io import schema_template
        schema_template(load_config(a.config)).to_csv(a.out, index=False); print(f"wrote {a.out}")
    elif a.cmd == "prepare":
        from .io import prepare_form_export, read_table
        df = prepare_form_export(read_table(a.export), load_config(a.config))
        df.to_csv(a.out, index=False); print(f"wrote {a.out}: {len(df)} rows, {df.shape[1]} columns (identifiers dropped)")
    elif a.cmd == "validate":
        from .io import load_responses, validate_responses
        cfg = load_config(a.config); rep = validate_responses(load_responses(a.data, cfg), cfg)
        print(json.dumps(rep, indent=2)); return 0 if rep["ok"] else 1
    elif a.cmd == "run":
        from .pipeline import run
        s = run(a.data, a.out, a.config, a.ikb, a.calibration, a.group_col, a.cluster_col,
                run_r=not a.no_r, sensitivity=not a.no_sensitivity, make_figures=not a.no_figures)
        print(json.dumps({"n": s["framework"]["n"], "mode_comparison": s["framework"]["mode_comparison"]}, indent=1, default=float))
        print(f"outputs in {a.out}")
    elif a.cmd == "report":
        from .report import write_report
        print(f"wrote {write_report(a.records, a.id, a.out, a.mode)}")
    elif a.cmd == "review-packet":
        from .review_packet import build_packet
        k = build_packet(a.framework, a.out, a.n_cases, a.per_stratum)
        print(k.groupby(["stratum", "mode"]).size().unstack())
    elif a.cmd == "review-analyse":
        from .expert_review import run as er_run
        res = er_run([Path(p) for p in a.ratings], Path(a.key), Path(a.out))
        print(json.dumps(res, indent=1, default=float)[:3000])
    elif a.cmd == "synthetic":
        from .synthetic import generate
        df = generate(a.n, a.seed); df.to_csv(a.out, index=False); print(f"wrote {a.out}: {len(df)} SYNTHETIC rows")
    elif a.cmd == "ikb-export":
        import pandas as pd
        from .ikb import load_ikb
        rows = [{"id": r["id"], "name": r["name"], "category": r["category"], "function": r["function"],
                 "com_b": "; ".join(r["com_b"]), "domains": "; ".join(r["domains"]),
                 "targets_patterns": "; ".join(r["targets_patterns"]), "targets_barriers": "; ".join(r.get("targets_barriers", [])),
                 "requires": "; ".join(f"{q['field']} {'>= ' + str(q['min']) if 'min' in q else '<= ' + str(q['max'])}" for q in r["requires"]),
                 "deprioritise_if": "; ".join(r["deprioritise_if"]), "level": r["level"],
                 "evidence_class": r.get("evidence_class"), "evidence_status": r["evidence_status"],
                 "references": "; ".join(e.get("ref_id", "") for e in r["evidence"])} for r in load_ikb(a.ikb)]
        pd.DataFrame(rows).to_csv(a.out, index=False); print(f"wrote {a.out}: {len(rows)} interventions")
    return 0


if __name__ == "__main__":
    sys.exit(main())

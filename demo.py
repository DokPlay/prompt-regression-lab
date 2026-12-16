"""Compare two prompts against a labeled suite."""

import argparse
import json
import os
from pathlib import Path

from evaluation import evaluate
from llm import complete
from reports import save

ROOT = Path(__file__).resolve().parent


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig").strip()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send each ticket to the configured endpoint twice",
    )
    parser.add_argument(
        "--reverse", action="store_true", help="Swap baseline and candidate"
    )
    parser.add_argument("--suite", type=Path, help="Custom JSON suite (live only)")
    parser.add_argument(
        "--baseline", type=Path, help="Custom baseline system prompt (live only)"
    )
    parser.add_argument(
        "--candidate", type=Path, help="Custom candidate system prompt (live only)"
    )
    parser.add_argument(
        "--max-regressions", type=int, default=0, help="Allowed newly failing cases"
    )
    parser.add_argument(
        "--out", type=Path, default=Path("output"), help="Report directory"
    )
    args = parser.parse_args(argv)
    if not args.live and any((args.suite, args.baseline, args.candidate)):
        parser.error(
            "Custom inputs require --live. Fixtures cover only the bundled examples."
        )
    if args.live and not all(
        os.getenv(k, "").strip() for k in ("LLM_BASE_URL", "LLM_MODEL")
    ):
        parser.error("Set LLM_BASE_URL and LLM_MODEL before using --live")
    paths = [
        args.baseline or ROOT / "prompts/v1.txt",
        args.candidate or ROOT / "prompts/v2.txt",
    ]
    if args.reverse:
        paths.reverse()
    roles = ("baseline", "candidate")
    versions = {role: path.stem for role, path in zip(roles, paths)}
    try:
        cases = json.loads(read(args.suite or ROOT / "cases.json"))
        fixtures = None
        if not args.live:
            data = json.loads(read(ROOT / "fixtures.json"))
            fixtures = {role: data[version] for role, version in versions.items()}
        report = evaluate(
            cases,
            read(paths[0]),
            read(paths[1]),
            call=complete if args.live else None,
            fixtures=fixtures,
            max_regressions=args.max_regressions,
        )
        report["versions"] = versions
        save(report, args.out)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print("LIVE MODEL" if args.live else "OFFLINE FIXTURE | illustrative responses")
    for role, m in report["metrics"].items():
        print(
            f"{role} ({versions[role]}) {m['accuracy']:.1%} | {m['failures']} failed incl. {m['errors']} errors"
        )
    for row in report["cases"]:
        print(row["id"], row["change"], sep=" | ")
    passed = report["gate"]["passed"]
    print(
        "PASS" if passed else "FAIL",
        "|",
        args.out / "report.html",
        "|",
        args.out / "report.json",
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

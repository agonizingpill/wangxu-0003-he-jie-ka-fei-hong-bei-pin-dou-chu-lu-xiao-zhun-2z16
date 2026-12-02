"""Run the paired rise-rate method study from the command line.

The run freezes its sample at ``--as-of`` (defaults to now in
Asia/Shanghai), evaluates both the original two-point algorithm and the
last-minute OLS fit on the shared sample/folds, and writes a JSON report plus
a Chinese Markdown summary under the output directory.

Examples (from the ``backend/`` directory)::

    python -m scripts.rise_rate_study --source demo \\
        --as-of 2026-11-28T12:00:00+08:00

    python -m scripts.rise_rate_study --source dense-demo \\
        --as-of 2026-12-02T12:00:00+08:00

    python -m scripts.rise_rate_study --source json \\
        --input /path/to/reference_curves.json

    DATABASE_URL=... python -m scripts.rise_rate_study --source db
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

# Allow both ``python -m scripts.rise_rate_study`` and
# ``python scripts/rise_rate_study.py`` from the backend tree.
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from domain.rise_study import (  # noqa: E402
    StudyInputError,
    load_records,
    render_markdown,
    report_to_dict,
    run_study,
)
from domain.rise_fixtures import canonical_demo_records, dense_study_records  # noqa: E402

SHANGHAI = ZoneInfo("Asia/Shanghai")
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "rise-rate-study"


def parse_as_of(value: str | None) -> datetime:
    if value is None:
        return datetime.now(SHANGHAI)
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=SHANGHAI)
    return parsed.astimezone(SHANGHAI)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="按拼方×滚筒对照原升速算法与末分钟拟合的逐折平衡准确率")
    parser.add_argument(
        "--source", choices=("json", "demo", "dense-demo", "db"),
        default="dense-demo", help="参考曲线来源（默认 dense-demo 合成稠密场景）")
    parser.add_argument("--input", type=Path,
                        help="--source json 时的曲线 JSON/JSONL 文件")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f"报告输出根目录（默认 {DEFAULT_OUTPUT_DIR}）")
    parser.add_argument("--as-of", help="开评/样本冻结时刻 ISO-8601（默认当前上海时间）")
    parser.add_argument("--window-seconds", type=int, default=60,
                        help="末分钟拟合窗口秒数（默认 60）")
    parser.add_argument("--max-attempts", type=int, default=3,
                        help="计算失败时在同一冻结样本上的最大尝试次数（默认 3）")
    parser.add_argument("--blend", action="append", help="只评估指定拼方，可重复")
    parser.add_argument("--roaster", action="append",
                        choices=("drum-a", "drum-b"), help="只评估指定滚筒，可重复")
    parser.add_argument("--no-markdown", action="store_true",
                        help="只写 JSON，不写 Markdown 摘要")
    return parser


def load_corpus(args: argparse.Namespace, as_of: datetime):
    if args.source == "json":
        if args.input is None:
            raise StudyInputError("--source json requires --input")
        return load_records(args.input)
    if args.source == "demo":
        return canonical_demo_records(as_of)
    if args.source == "dense-demo":
        return dense_study_records(as_of)
    if args.source == "db":
        from domain.reference import load_study_records
        from core.db import transaction

        with transaction() as conn:
            return load_study_records(conn)
    raise StudyInputError(f"unsupported source {args.source!r}")  # pragma: no cover


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        as_of = parse_as_of(args.as_of)
        records = load_corpus(args, as_of)
        report = run_study(
            records,
            as_of=as_of,
            window_seconds=args.window_seconds,
            max_attempts=args.max_attempts,
            source=args.source,
            blends=set(args.blend) if args.blend else None,
            roasters=set(args.roaster) if args.roaster else None,
        )
        payload = report_to_dict(report)
        run_dir = args.output_dir / report.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        json_path = run_dir / "report.json"
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        latest_path = args.output_dir / "latest-report.json"
        latest_path.parent.mkdir(parents=True, exist_ok=True)
        latest_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        markdown = render_markdown(report)
        if not args.no_markdown:
            (run_dir / "report.md").write_text(markdown, encoding="utf-8")
            (args.output_dir / "latest-report.md").write_text(markdown, encoding="utf-8")
        print(markdown)
        print(f"[rise-study] JSON report: {json_path}")
        if not args.no_markdown:
            print(f"[rise-study] Markdown report: {run_dir / 'report.md'}")
        return 0 if report.overall_status == "completed" else 2
    except (StudyInputError, OSError, json.JSONDecodeError) as exc:
        print(f"[rise-study] input/run error: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

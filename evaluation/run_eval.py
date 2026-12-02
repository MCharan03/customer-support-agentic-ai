"""Small, viva-friendly evaluation harness.

    python -m evaluation.run_eval                 # classifier + RAG
    python -m evaluation.run_eval --mode rag
    python -m evaluation.run_eval --mode classifier --report data/eval/classifier.json
    python -m evaluation.run_eval --strict        # fail if a main metric is below 80%

Classifier metrics: category accuracy, routing accuracy, exception-flag accuracy,
escalation-flag accuracy, mean confidence, mean latency.

RAG metrics: source hit@k, keyword coverage, MRR, mean latency.

The datasets are plain JSON so they can be reviewed and extended during the viva.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from agents.classifier.agent import QueryClassifierAgent
from config import get_settings
from errors import ServiceError
from models.schemas import Evidence
from retrieval.ingest import ensure_knowledge
from retrieval.retriever import retrieve

DATASETS = Path(__file__).resolve().parent / "datasets"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = PROJECT_ROOT / "data" / "eval" / "report.json"


def load_cases(filename: str) -> list[dict[str, Any]]:
    path = DATASETS / filename
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path} must contain a non-empty JSON array")
    for index, case in enumerate(data):
        if not isinstance(case, dict) or not case.get("id") or "query" not in case:
            raise ValueError(f"{path} case {index} needs an id and a query")
    return data


def _ratio(correct: int, total: int) -> float | None:
    return round(correct / total, 4) if total else None


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def evaluate_classifier_cases(cases: list[dict[str, Any]], agent: Any) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for case in cases:
        if "expected_error" not in case and "expected_category" not in case:
            raise ValueError(
                f"classifier case {case.get('id')} needs expected_category or expected_error"
            )
        started = time.perf_counter()
        classification = None
        error: str | None = None
        try:
            classification = agent.classify(str(case["id"]), str(case["query"]))
        except ServiceError as exc:
            error = exc.code
        except Exception as exc:  # noqa: BLE001 - report, never abort the whole run
            error = f"{type(exc).__name__}: {exc}"
        latency_ms = round((time.perf_counter() - started) * 1000, 1)

        if "expected_error" in case:
            expected_error = str(case["expected_error"])
            results.append(
                {
                    "id": case["id"],
                    "query": case["query"],
                    "expected_error": expected_error,
                    "actual_error": error,
                    "expected_category": None,
                    "actual_category": None,
                    "category_ok": None,
                    "expected_specialist": None,
                    "actual_specialist": None,
                    "routing_ok": None,
                    "expected_exception": None,
                    "actual_exception": None,
                    "exception_ok": None,
                    "expected_escalation": None,
                    "actual_escalation": None,
                    "escalation_ok": None,
                    "confidence": None,
                    "latency_ms": latency_ms,
                    "pass": error == expected_error,
                }
            )
            continue

        actual_category = classification.category if classification else None
        actual_specialist = classification.specialist if classification else None
        actual_exception = classification.exception_requested if classification else None
        actual_escalation = classification.requires_escalation if classification else None

        expected_category = case.get("expected_category")
        expected_exception = case.get("expected_exception")
        expected_escalation = case.get("expected_escalation")
        category_ok = (
            (actual_category == expected_category)
            if expected_category is not None
            else None
        )
        routing_ok = (
            (actual_specialist == case.get("expected_specialist"))
            if "expected_specialist" in case
            else None
        )
        exception_ok = (
            (actual_exception == expected_exception)
            if expected_exception is not None
            else None
        )
        escalation_ok = (
            (actual_escalation == expected_escalation)
            if expected_escalation is not None
            else None
        )
        checks = [
            value
            for value in (category_ok, routing_ok, exception_ok, escalation_ok)
            if value is not None
        ]
        results.append(
            {
                "id": case["id"],
                "query": case["query"],
                "expected_error": None,
                "actual_error": error,
                "expected_category": expected_category,
                "actual_category": actual_category,
                "category_ok": category_ok,
                "expected_specialist": case.get("expected_specialist"),
                "actual_specialist": actual_specialist,
                "routing_ok": routing_ok,
                "expected_exception": expected_exception,
                "actual_exception": actual_exception,
                "exception_ok": exception_ok,
                "expected_escalation": expected_escalation,
                "actual_escalation": actual_escalation,
                "escalation_ok": escalation_ok,
                "confidence": round(classification.confidence, 4) if classification else None,
                "latency_ms": latency_ms,
                "pass": bool(checks) and all(checks) and error is None,
            }
        )

    def count(field: str) -> tuple[int, int]:
        applicable = [item for item in results if item[field] is not None]
        return sum(1 for item in applicable if item[field] is True), len(applicable)

    category_correct, category_total = count("category_ok")
    routing_correct, routing_total = count("routing_ok")
    exception_correct, exception_total = count("exception_ok")
    escalation_correct, escalation_total = count("escalation_ok")
    confidences = [item["confidence"] for item in results if item["confidence"] is not None]
    latencies = [item["latency_ms"] for item in results]

    return {
        "total": len(results),
        "passed": sum(1 for item in results if item["pass"]),
        "category_correct": category_correct,
        "category_total": category_total,
        "category_accuracy": _ratio(category_correct, category_total),
        "routing_correct": routing_correct,
        "routing_total": routing_total,
        "routing_accuracy": _ratio(routing_correct, routing_total),
        "exception_correct": exception_correct,
        "exception_total": exception_total,
        "exception_accuracy": _ratio(exception_correct, exception_total),
        "escalation_correct": escalation_correct,
        "escalation_total": escalation_total,
        "escalation_accuracy": _ratio(escalation_correct, escalation_total),
        "mean_confidence": _mean(confidences),
        "mean_latency_ms": _mean(latencies),
        "cases": results,
    }


def evaluate_rag_cases(
    cases: list[dict[str, Any]],
    retrieve_fn: Callable[..., list[Evidence]] = retrieve,
    top_k: int | None = None,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for case in cases:
        if not case.get("expected_sources"):
            raise ValueError(f"RAG case {case.get('id')} needs expected_sources")
        limit = top_k or int(case.get("k", 4))
        started = time.perf_counter()
        evidence: list[Evidence] = []
        error: str | None = None
        try:
            evidence = retrieve_fn(str(case["query"]), top_k=limit)
        except Exception as exc:  # noqa: BLE001 - report, never abort the whole run
            error = f"{type(exc).__name__}: {exc}"
        latency_ms = round((time.perf_counter() - started) * 1000, 1)

        expected_sources = [str(item) for item in case.get("expected_sources", [])]
        expected_keywords = [str(item).lower() for item in case.get("expected_keywords", [])]
        sources = [item.source for item in evidence]
        rank = next(
            (
                index + 1
                for index, source in enumerate(sources)
                if source in expected_sources
            ),
            None,
        )
        joined = " ".join(item.text.lower() for item in evidence)
        missing_keywords = [
            keyword for keyword in expected_keywords if keyword not in joined
        ]
        source_hit = rank is not None
        keyword_ok = not missing_keywords
        results.append(
            {
                "id": case["id"],
                "query": case["query"],
                "top_k": limit,
                "expected_sources": expected_sources,
                "expected_keywords": expected_keywords,
                "sources": sources,
                "source_rank": rank,
                "source_hit": source_hit,
                "mrr": round(1 / rank, 4) if rank else 0.0,
                "missing_keywords": missing_keywords,
                "keyword_ok": keyword_ok,
                "latency_ms": latency_ms,
                "error": error,
                "pass": source_hit and keyword_ok and error is None,
            }
        )

    source_hits = sum(1 for item in results if item["source_hit"])
    keyword_hits = sum(1 for item in results if item["keyword_ok"])
    return {
        "total": len(results),
        "passed": sum(1 for item in results if item["pass"]),
        "top_k": top_k or "per-case",
        "source_hits": source_hits,
        "source_hit_rate": _ratio(source_hits, len(results)),
        "keyword_hits": keyword_hits,
        "keyword_accuracy": _ratio(keyword_hits, len(results)),
        "mrr": _mean([item["mrr"] for item in results]),
        "mean_latency_ms": _mean([item["latency_ms"] for item in results]),
        "cases": results,
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _print_classifier_report(report: dict[str, Any]) -> None:
    print(
        f"\n=== Classifier evaluation ({report['total']} cases, "
        f"model={report.get('model', 'unknown')}) ==="
    )
    for case in report["cases"]:
        expected = case["expected_category"] or case["expected_error"]
        actual = case["actual_category"] or case["actual_error"] or "none"
        print(
            f"{case['id']:<8} {'PASS' if case['pass'] else 'FAIL':<4} "
            f"expected={str(expected):<18} actual={str(actual):<18} "
            f"specialist={case['actual_specialist'] or '-'}"
        )
    print(
        f"  category accuracy : {report['category_correct']}/{report['category_total']} "
        f"({_pct(report['category_accuracy'])})"
    )
    print(
        f"  routing accuracy  : {report['routing_correct']}/{report['routing_total']} "
        f"({_pct(report['routing_accuracy'])})"
    )
    print(
        f"  exception flag    : {report['exception_correct']}/{report['exception_total']} "
        f"({_pct(report['exception_accuracy'])})"
    )
    print(
        f"  escalation flag   : {report['escalation_correct']}/{report['escalation_total']} "
        f"({_pct(report['escalation_accuracy'])})"
    )
    print(f"  mean confidence   : {report['mean_confidence']}")
    print(f"  mean latency      : {report['mean_latency_ms']} ms")


def _print_rag_report(report: dict[str, Any], embedding_provider: str) -> None:
    print(
        f"\n=== RAG evaluation ({report['total']} cases, top_k={report['top_k']}, "
        f"embedder={embedding_provider}) ==="
    )
    for case in report["cases"]:
        sources = ", ".join(case["sources"]) or "-"
        print(
            f"{case['id']:<8} {'PASS' if case['pass'] else 'FAIL':<4} "
            f"hit={case['source_hit']} mrr={case['mrr']:.2f} sources={sources}"
        )
        if case["missing_keywords"]:
            print(f"         missing keywords: {', '.join(case['missing_keywords'])}")
        if case["error"]:
            print(f"         error: {case['error']}")
    print(
        f"  source hit@{report['top_k']}   : {report['source_hits']}/{report['total']} "
        f"({_pct(report['source_hit_rate'])})"
    )
    print(
        f"  keyword coverage  : {report['keyword_hits']}/{report['total']} "
        f"({_pct(report['keyword_accuracy'])})"
    )
    print(f"  MRR               : {report['mrr']}")
    print(f"  mean latency      : {report['mean_latency_ms']} ms")


def _ollama_ready() -> tuple[bool, str]:
    settings = get_settings()
    url = settings.ollama_base_url.rstrip("/")
    try:
        response = httpx.get(f"{url}/api/tags", timeout=5.0)
    except httpx.HTTPError as exc:
        return False, f"Ollama is unreachable at {url}: {exc}"
    if response.status_code >= 400:
        return False, f"Ollama returned HTTP {response.status_code}"
    try:
        names = [model.get("name", "") for model in response.json().get("models", [])]
    except ValueError:
        return False, "Ollama returned an invalid /api/tags response"
    model = settings.ollama_model
    if (
        model in names
        or f"{model}:latest" in names
        or any(name.split(":")[0] == model for name in names)
    ):
        return True, model
    return False, f"Ollama model '{model}' is not installed. Run: ollama pull {model}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evaluation.run_eval",
        description="Evaluate classifier and RAG accuracy on the NovaCart datasets",
    )
    parser.add_argument(
        "--mode", choices=["all", "classifier", "rag"], default="all"
    )
    parser.add_argument("--k", type=int, default=None, help="Override top_k for RAG")
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 when category accuracy or source hit rate is below 80%%",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": args.mode,
        "settings": {
            "ollama_model": settings.ollama_model,
            "embedding_provider": settings.embedding_provider,
            "retrieval_top_k": settings.retrieval_top_k,
        },
    }
    exit_code = 0

    if args.mode in {"rag", "all"}:
        try:
            ensure_knowledge()
            rag_cases = load_cases("rag_cases.json")
            rag_report = evaluate_rag_cases(rag_cases, top_k=args.k)
        except Exception as exc:  # noqa: BLE001 - CLI must report the real failure
            print(f"ERROR: RAG evaluation failed: {type(exc).__name__}: {exc}")
            return 2
        report["rag"] = rag_report
        _print_rag_report(rag_report, settings.embedding_provider)

    if args.mode in {"classifier", "all"}:
        ready, detail = _ollama_ready()
        if not ready:
            print(f"ERROR: {detail}")
            exit_code = 2
        else:
            try:
                classifier_cases = load_cases("classifier_cases.json")
                classifier_report = evaluate_classifier_cases(
                    classifier_cases, QueryClassifierAgent()
                )
            except Exception as exc:  # noqa: BLE001 - CLI must report the real failure
                print(f"ERROR: classifier evaluation failed: {type(exc).__name__}: {exc}")
                exit_code = 2
            else:
                classifier_report["model"] = settings.ollama_model
                report["classifier"] = classifier_report
                _print_classifier_report(classifier_report)

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nJSON report written to {report_path}")

    if args.strict and exit_code == 0:
        failures: list[str] = []
        classifier = report.get("classifier")
        if classifier and (classifier.get("category_accuracy") or 0) < 0.8:
            failures.append(
                f"category accuracy {_pct(classifier.get('category_accuracy'))} < 80%"
            )
        rag = report.get("rag")
        if rag and (rag.get("source_hit_rate") or 0) < 0.8:
            failures.append(f"RAG source hit rate {_pct(rag.get('source_hit_rate'))} < 80%")
        if failures:
            print("STRICT MODE FAILED: " + "; ".join(failures))
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

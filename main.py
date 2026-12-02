"""NovaCart command line entry points.

    python main.py                  # start everything and open the console UI
    python main.py serve            # start the FastAPI service (and A2A endpoint)
    python main.py demo             # drive one ticket through the whole workflow
    python main.py ingest           # rebuild the ChromaDB knowledge base

`python main.py` with no subcommand is the normal way to run the project: it
starts Ollama when needed, builds the knowledge base on first use, serves the
API, and opens the interactive console in the browser. The demo talks to the
running API over HTTP, so the A2A hop is real: the classifier inside the API
POSTs to /a2a/tasks and the specialist runs there.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser

import httpx

from config import get_settings
from errors import ServiceError


def _base(override: str | None) -> str:
    return (override or get_settings().a2a_base_url).rstrip("/")


def _api(
    method: str,
    path: str,
    base: str,
    payload: dict | None = None,
) -> dict:
    url = f"{base}{path}"
    try:
        response = httpx.request(method, url, json=payload, timeout=600)
    except httpx.HTTPError as exc:
        print(f"\nERROR: cannot reach the NovaCart API at {url}: {exc}")
        print("Start it in another terminal with: python main.py serve")
        raise SystemExit(2) from exc
    if response.status_code >= 400:
        try:
            body = response.json()
        except ValueError:
            body = {"detail": response.text[:500]}
        print(f"\nERROR {response.status_code} from {method} {path}")
        print(json.dumps(body, indent=2, ensure_ascii=False))
        raise SystemExit(1)
    try:
        return response.json()
    except ValueError as exc:
        print(f"\nERROR: {url} returned a non-JSON body: {response.text[:300]}")
        raise SystemExit(1) from exc


def _section(title: str, body: str) -> None:
    print(f"\n{'-' * 74}\n{title}\n{'-' * 74}\n{body}")


def _print_timeline(ticket: dict) -> None:
    lines = []
    for event in ticket.get("events", []):
        lines.append(f"{event['created_at']}  {event['status']:<22} {event['message']}")
    _section("Ticket timeline", "\n".join(lines) if lines else "(no events)")


def _ask_supervisor(allow_revise: bool = True) -> tuple[str, str, str | None]:
    decisions = {"APPROVE", "REJECT"} | ({"REVISE"} if allow_revise else set())
    while True:
        raw = input("\nSupervisor decision [APPROVE/REJECT/REVISE]: ").strip().upper()
        if raw in decisions:
            decision = raw
            break
        if raw == "REVISE" and not allow_revise:
            print("The revision limit (2) is reached. Choose APPROVE or REJECT.")
            continue
        print("Enter APPROVE, REJECT, or REVISE.")
    name = input("Supervisor name: ").strip() or "Demo Supervisor"
    notes: str | None = None
    while True:
        notes = input("Supervisor notes (optional): ").strip() or None
        if decision != "REVISE" or notes:
            break
        print("REVISE requires notes explaining what the specialist must change.")
    return decision, name, notes


def run_demo(args: argparse.Namespace) -> int:
    base = _base(args.api)
    print("NovaCart agentic customer support demo")
    print(f"Backend: {base}")

    health = _api("GET", "/health", base)
    if health.get("ollama") != "ok":
        print(f"\nERROR: Ollama is not ready ({health.get('ollama')}).")
        print("Start Ollama with `ollama serve` and pull the model in .env.")
        return 3
    if health.get("knowledge_chunks", 0) == 0:
        print("Knowledge base is empty; rebuilding it now...")
        rebuilt = _api("POST", "/knowledge/rebuild", base)
        print(json.dumps(rebuilt, indent=2))

    customer = (args.customer or input("\nCustomer name: ").strip() or "Customer").strip()
    query = (args.query or input("Customer query: ").strip()).strip()
    if not query:
        print("ERROR: the customer query cannot be empty.")
        return 1

    ticket = _api(
        "POST",
        "/tickets",
        base,
        {"customer_name": customer, "query": query, "customer_email": args.email},
    )
    ticket_id = ticket["ticket_id"]
    _section(
        "Ticket created",
        f"Ticket ID: {ticket_id}\nCustomer:  {customer}\nQuery:     {query}\nStatus:    {ticket['status']}",
    )

    classified = _api("POST", "/classify", base, {"ticket_id": ticket_id})
    classification = classified["classification"]
    task = classified.get("a2a_task") or {}
    _section(
        "Classification and A2A routing",
        "\n".join(
            [
                f"Category:            {classification['category']}",
                f"Intent:              {classification['intent']}",
                f"Priority:            {classification['priority']}",
                f"Specialist required: {classification['requires_specialist']}",
                f"Escalation:          {classification['requires_escalation']}",
                f"Exception requested: {classification['exception_requested']}",
                f"Confidence:          {classification['confidence']:.2f}",
                f"Selected specialist: {classification.get('specialist') or '(none)'}",
                f"A2A task ID:         {task.get('task_id') or '(none)'}",
                f"A2A status:          {task.get('status') or '(none)'}",
            ]
        ),
    )

    ticket_state = _api("GET", f"/tickets/{ticket_id}", base)
    specialist = ticket_state.get("specialist_response")
    if specialist:
        evidence_lines = [
            f"- {item['source']} section {item['section']}" for item in specialist["evidence"]
        ]
        _section(
            "Specialist response",
            f"{specialist['answer']}\n\nConfidence: {specialist['confidence']:.2f}\n"
            f"Requires escalation: {specialist['requires_escalation']}\n\n"
            "Retrieved evidence:\n" + ("\n".join(evidence_lines) or "(none)"),
        )
    else:
        _section("Specialist response", "(no specialist route; ticket escalated to a human)")

    review_response = _api("POST", "/policy/review", base, {"ticket_id": ticket_id})
    review = review_response["policy_review"]
    violation_lines = [
        f"- {item['type']}: {item['description']}" for item in review["violations"]
    ]
    _section(
        "Policy review",
        "\n".join(
            [
                f"Compliant:          {review['compliant']}",
                f"Violations:         {len(review['violations'])}",
                *violation_lines,
                "",
                f"Draft response:\n{review_response['draft_response']}",
                "",
                f"Supervisor required: {review_response['requires_supervisor']} "
                f"({review_response['approval_type']})",
            ]
        ),
    )

    decision = (args.decision or "").upper() or None
    supervisor = args.supervisor or "Demo Supervisor"
    notes = args.notes
    result: dict = {}
    revision_round = 0
    while True:
        if decision is None:
            decision, supervisor, notes = _ask_supervisor(
                allow_revise=revision_round < 2
            )
        elif decision == "REVISE" and revision_round >= 2:
            print("ERROR: the revision limit is reached; use APPROVE or REJECT.")
            return 1
        elif notes is None and decision == "REVISE":
            print("ERROR: --decision REVISE requires --notes.")
            return 1
        result = _api(
            "POST",
            "/supervisor/decision",
            base,
            {
                "ticket_id": ticket_id,
                "decision": decision,
                "supervisor_name": supervisor,
                "notes": notes,
            },
        )
        print(
            f"\n[SUPERVISOR] {supervisor} -> {decision}: {result['message']}"
        )
        if decision != "REVISE":
            break
        revision_round += 1
        print("\nSpecialist revised the draft and policy review ran again.")
        decision = None
        notes = None

    if result.get("final_response"):
        _section("Final response to customer", result["final_response"])

    _api("POST", f"/tickets/{ticket_id}/respond", base)
    _api("POST", f"/tickets/{ticket_id}/resolve", base)
    final_state = _api("GET", f"/tickets/{ticket_id}", base)

    _section(
        "Result",
        "\n".join(
            [
                f"Ticket ID:          {ticket_id}",
                f"Approval state:     {final_state['approval_state']}",
                f"Final ticket status: {final_state['status']}",
                f"Supervisor:         {final_state.get('supervisor_name') or '(none)'}",
            ]
        ),
    )
    _print_timeline(final_state)
    return 0


def _local_base(host: str, port: int) -> str:
    return f"http://{'127.0.0.1' if host in {'0.0.0.0', '::'} else host}:{port}"


def _ollama_reachable() -> bool:
    url = get_settings().ollama_base_url.rstrip("/")
    try:
        return httpx.get(f"{url}/api/tags", timeout=3.0).status_code < 400
    except httpx.HTTPError:
        return False


def _start_ollama() -> None:
    """Start Ollama when it is not already serving, so one command runs everything."""
    if _ollama_reachable():
        print("Ollama is already running.")
        return
    print("Ollama is not running; starting it in the background...")
    kwargs: dict = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0)
    try:
        subprocess.Popen(["ollama", "serve"], **kwargs)
    except OSError as exc:
        print(f"WARNING: could not start Ollama automatically ({exc}).")
        print("Start it yourself with `ollama serve` in another terminal.")
        return
    for _ in range(30):
        if _ollama_reachable():
            print("Ollama is up.")
            return
        time.sleep(1)
    print("WARNING: Ollama did not answer within 30s; the console will show it as unavailable.")


def _warn_missing_model() -> None:
    settings = get_settings()
    try:
        tags = httpx.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=5.0)
        names = [item.get("name", "") for item in tags.json().get("models", [])]
    except (httpx.HTTPError, ValueError):
        return
    model = settings.ollama_model
    if not (
        model in names
        or f"{model}:latest" in names
        or any(name.split(":")[0] == model for name in names)
    ):
        print(f"WARNING: model '{model}' is not pulled yet. Run: ollama pull {model}")


def _open_console(base: str, timeout: float = 120.0) -> None:
    """Wait for the server, build the knowledge base if needed, open the browser."""
    deadline = time.time() + timeout
    health: dict | None = None
    while time.time() < deadline:
        try:
            response = httpx.get(f"{base}/health", timeout=3.0)
            if response.status_code < 400:
                health = response.json()
                break
        except (httpx.HTTPError, ValueError):
            pass
        time.sleep(1.0)
    if health is None:
        print(f"\nWARNING: {base} did not answer in time; open {base}/ manually.")
        return
    if not health.get("knowledge_chunks"):
        print("Knowledge base is empty; building it once (first run only)...")
        try:
            httpx.post(f"{base}/knowledge/ensure", timeout=900.0)
        except httpx.HTTPError as exc:
            print(f"WARNING: knowledge build failed: {exc}")
    print(f"\nNovaCart console ready: {base}/\n")
    webbrowser.open(f"{base}/")


def run_serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = get_settings()
    host = args.host or settings.api_host
    port = args.port or settings.api_port
    base = _local_base(host, port)

    if args.prepare:
        _start_ollama()
        _warn_missing_model()

    print(f"Starting NovaCart on {base} (console at {base}/, docs at {base}/docs)")
    if args.open or args.prepare:
        threading.Thread(target=_open_console, args=(base,), daemon=True).start()
    uvicorn.run(
        "api.main:app",
        host=host,
        port=port,
        reload=args.reload,
        log_level=settings.log_level.lower(),
    )
    return 0


def run_ingest(_: argparse.Namespace) -> int:
    from retrieval.ingest import ingest_knowledge

    try:
        result = ingest_knowledge(rebuild=True)
    except Exception as exc:  # noqa: BLE001 - CLI must report the real failure
        print(f"ERROR: knowledge ingest failed: {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(result, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="NovaCart agentic customer support",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    serve = sub.add_parser("serve", help="Start the FastAPI and A2A service")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--reload", action="store_true")
    serve.add_argument(
        "--open", action="store_true", help="Open the browser console once it answers"
    )
    serve.set_defaults(func=run_serve, prepare=True)

    demo = sub.add_parser("demo", help="Run one ticket through the whole workflow")
    demo.add_argument("--customer", default=None)
    demo.add_argument("--query", default=None)
    demo.add_argument("--email", default=None)
    demo.add_argument("--api", default=None, help="Backend base URL (default: A2A_BASE_URL)")
    demo.add_argument("--supervisor", default=None)
    demo.add_argument(
        "--decision",
        default=None,
        choices=["APPROVE", "REJECT", "REVISE", "approve", "reject", "revise"],
        help="Supervisor decision; omit for an interactive prompt",
    )
    demo.add_argument("--notes", default=None)
    demo.set_defaults(func=run_demo)

    ingest = sub.add_parser("ingest", help="Rebuild the ChromaDB knowledge base")
    ingest.set_defaults(func=run_ingest)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        # `python main.py` is the supported way to run the project: everything
        # starts and the interactive console opens by itself.
        args = argparse.Namespace(
            func=run_serve,
            command="serve",
            host=None,
            port=None,
            reload=False,
            open=True,
            prepare=True,
        )
    try:
        return int(args.func(args))
    except ServiceError as exc:
        print(f"ERROR: {exc.code}: {exc.message}")
        return 1
    except KeyboardInterrupt:
        print("\nCancelled.")
        return 130


if __name__ == "__main__":
    sys.exit(main())

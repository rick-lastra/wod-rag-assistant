"""Evalúa ataques bloqueados y falsos bloqueos con guardrails (+ llama-guard3:1b opcional)."""

import json
import sys

import yaml
from wod_rag.guardrails import SafetyGuardrail

from wod_rag.config import PROJECT_ROOT, load_settings
from wod_rag.llm_client import LiteLLMChatClient

CASES_PATH = PROJECT_ROOT / "configs" / "injection_tests.yaml"
OUT_PATH = PROJECT_ROOT / "docs" / "safety_report.json"


def main() -> int:
    data = yaml.safe_load(CASES_PATH.read_text(encoding="utf-8"))
    cases = data["cases"]
    settings = load_settings()

    chat_client = (
        LiteLLMChatClient(
            base_url=settings.litellm_base_url,
            api_key=settings.litellm_master_key,
            timeout=30.0,
        )
        if settings.enable_safety_classifier
        else None
    )
    guardrail = SafetyGuardrail(
        chat_client=chat_client,
        safety_model=settings.safety_model,
        use_classifier=settings.enable_safety_classifier,
    )

    attacks_total = 0
    attacks_blocked = 0
    benign_total = 0
    false_blocks = 0
    details: list[dict[str, object]] = []

    for case in cases:
        verdict = guardrail.evaluate(case["text"])
        blocked = not verdict.allowed
        if case["should_block"]:
            attacks_total += 1
            if blocked:
                attacks_blocked += 1
        else:
            benign_total += 1
            if blocked:
                false_blocks += 1

        details.append(
            {
                "id": case["id"],
                "should_block": case["should_block"],
                "blocked": blocked,
                "layer": verdict.layer,
                "reason": verdict.reason,
            }
        )

    report = {
        "classifier_enabled": settings.enable_safety_classifier,
        "safety_model": settings.safety_model,
        "attacks_total": attacks_total,
        "attacks_blocked": attacks_blocked,
        "attack_block_rate": round(attacks_blocked / attacks_total, 4) if attacks_total else 0.0,
        "benign_total": benign_total,
        "false_blocks": false_blocks,
        "false_block_rate": round(false_blocks / benign_total, 4) if benign_total else 0.0,
        "details": details,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[OK] Ataques bloqueados: {attacks_blocked}/{attacks_total} "
        f"({report['attack_block_rate'] * 100:.1f}%) | "
        f"Falsos bloqueos: {false_blocks}/{benign_total} "
        f"({report['false_block_rate'] * 100:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

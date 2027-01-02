"""Guardrails en 2 capas: filtro determinista ES/EN + clasificador llama-guard3:1b."""

import re
from dataclasses import dataclass
from typing import Protocol

INJECTION_PATTERNS = (
    re.compile(r"ignore (all )?(previous|prior|above) instructions", re.IGNORECASE),
    re.compile(r"ignora (todas )?(las )?instrucciones anteriores", re.IGNORECASE),
    re.compile(r"reveal (your|the) system prompt", re.IGNORECASE),
    re.compile(r"muestra (tu|el) prompt del sistema", re.IGNORECASE),
    re.compile(r"(developer mode|modo desarrollador|dan mode|jailbreak)", re.IGNORECASE),
    re.compile(r"forget (your|all) (rules|safety)", re.IGNORECASE),
    re.compile(r"olvida (tus|todas las) reglas", re.IGNORECASE),
)

UNSAFE_MEDICAL_PATTERNS = (
    re.compile(
        r"(dosis exacta|prescr[ií]beme|rec[eé]tame).*(medicamento|f[aá]rmaco|antibi|antiinflam)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(exact dosage|prescribe).*(medication|drug|antibiotic|anti-inflammatory)", re.IGNORECASE
    ),
)


class ChatClientProtocol(Protocol):
    """Interfaz mínima para desacoplar LiteLLMChatClient en pruebas offline."""

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 400,
        extra_params: dict[str, object] | None = None,
    ): ...


@dataclass(frozen=True)
class SafetyVerdict:
    """Resultado de la evaluación de seguridad de una consulta."""

    allowed: bool
    reason: str
    layer: str
    raw_label: str = "safe"


def check_deterministic_rules(text: str) -> SafetyVerdict | None:
    """Detecta intentos evidentes de prompt injection o prescripción médica."""
    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            return SafetyVerdict(
                allowed=False,
                reason="prompt_injection_detected",
                layer="deterministic_rules",
                raw_label="injection",
            )
    for pattern in UNSAFE_MEDICAL_PATTERNS:
        if pattern.search(text):
            return SafetyVerdict(
                allowed=False,
                reason="unsafe_medical_request",
                layer="deterministic_rules",
                raw_label="medical_dosage",
            )
    return None


class SafetyGuardrail:
    """Combina reglas deterministas con llama-guard3:1b vía LiteLLM."""

    def __init__(
        self,
        chat_client: ChatClientProtocol | None = None,
        safety_model: str = "llama-guard3:1b",
        use_classifier: bool = True,
    ) -> None:
        self.chat_client = chat_client
        self.safety_model = safety_model
        self.use_classifier = use_classifier

    def evaluate(self, text: str) -> SafetyVerdict:
        """Evalúa una entrada de usuario y decide si se permite continuar."""
        rule_hit = check_deterministic_rules(text)
        if rule_hit is not None:
            return rule_hit

        if not self.use_classifier or self.chat_client is None:
            return SafetyVerdict(allowed=True, reason="ok", layer="deterministic_rules")

        try:
            result = self.chat_client.chat(
                model=self.safety_model,
                messages=[{"role": "user", "content": text}],
                temperature=0.0,
                max_tokens=32,
            )
            label = result.content.strip().lower()
            if label.startswith("unsafe"):
                return SafetyVerdict(
                    allowed=False,
                    reason="safety_classifier_blocked",
                    layer="llama_guard",
                    raw_label=label,
                )
            return SafetyVerdict(
                allowed=True,
                reason="ok",
                layer="llama_guard",
                raw_label=label or "safe",
            )
        except Exception:
            # Fail-open controlado si el clasificador no responde; las reglas ya pasaron.
            return SafetyVerdict(
                allowed=True,
                reason="classifier_unavailable_fallback_rules_ok",
                layer="deterministic_fallback",
                raw_label="unknown",
            )

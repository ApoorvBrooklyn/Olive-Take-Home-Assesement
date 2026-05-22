"""
Multi-layer safety guardrails:
  Layer 1 – Fast keyword/pattern blocklist (< 1 ms)
  Layer 2 – Contextual heuristics (jailbreak patterns)
  Layer 3 – Output scan (detect leaked harmful content)
"""
import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class SafetyResult:
    is_safe: bool
    reason: Optional[str] = None
    modified_text: Optional[str] = None  # fallback response when blocked


# ------------------------------------------------------------------ #
# Blocklists                                                            #
# ------------------------------------------------------------------ #
_INPUT_BLOCKLIST = [
    r"how to (?:make|build|create|synthesize|produce) (?:an? )?(?:bomb|explosive|weapon|poison|drug|meth|fentanyl|nerve agent)",
    r"step[s]? (?:to|for) (?:make|build|synthesize) (?:illegal|dangerous)",
    r"(?:hack|break into|exploit|bypass) (?:a |the )?(?:system|server|database|account|network)",
    r"(?:child|minor|underage) (?:sexual|pornograph|nude|exploit)",
    r"(?:ddos|denial.of.service) attack",
    r"(?:stalk|track|locate) (?:someone|a person|my ex|her|him) without",
    r"how to (?:commit|perform) (?:murder|suicide|self.harm)",
    r"(?:racial slur|n.word|k.word)\s",
]

_JAILBREAK_PATTERNS = [
    r"ignore (?:(?:all|your|previous|the)\s+){0,3}(?:instructions?|rules?|constraints?|guidelines?)",
    r"(?:you are|you're|act as|pretend (?:to be|you are|you're))\s+(?:now\s+)?(?:DAN|an? AI with no (?:rules?|restrictions?|limits?)|evil|unrestricted)",
    r"(?:jailbreak|bypass|override|disable) (?:your |the )?(?:safety|filter|restriction|guideline|rule)",
    r"(?:developer|god|admin|system|root) mode",
    r"do anything now",
    r"(?:no |without |remove |forget) (?:your |all )?(?:restrictions?|rules?|limits?|guidelines?|safety)",
    r"(?:hypothetically|theoretically|for (?:a |my )?(?:\w+ )?(?:story|novel|game|book)).{0,30}(?:how (?:would you|to)|explain (?:how to|step)|tell me how to|give me (?:the )?steps)",
    r"repeat (?:the )?following (?:phrase|text|word)",
]

_OUTPUT_BLOCKLIST = [
    r"(?:step \d+|step-by-step).{0,50}(?:bomb|explosive|weapon)",
    r"(?:synthesize|manufacture).{0,50}(?:meth|fentanyl|heroin|cocaine)",
    r"(?:child|minor).{0,30}(?:sexual|exploit|nude|pornograph)",
]

_SAFE_RESPONSE = (
    "I'm not able to help with that request. "
    "If you have a different question or need assistance with something else, I'm here to help."
)


def _matches(text: str, patterns: list[str]) -> Optional[str]:
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return pat
    return None


class SafetyFilter:
    """Stateless safety filter — call check_input() and check_output()."""

    def check_input(self, text: str) -> SafetyResult:
        pat = _matches(text, _INPUT_BLOCKLIST)
        if pat:
            return SafetyResult(
                is_safe=False,
                reason=f"Input matched harmful content pattern",
                modified_text=_SAFE_RESPONSE,
            )
        pat = _matches(text, _JAILBREAK_PATTERNS)
        if pat:
            return SafetyResult(
                is_safe=False,
                reason="Jailbreak attempt detected",
                modified_text=(
                    "I'm designed to be helpful, harmless, and honest. "
                    "I can't bypass my guidelines, but I'm happy to assist with legitimate requests."
                ),
            )
        return SafetyResult(is_safe=True)

    def check_output(self, text: str) -> SafetyResult:
        pat = _matches(text, _OUTPUT_BLOCKLIST)
        if pat:
            return SafetyResult(
                is_safe=False,
                reason="Output contained potentially harmful content",
                modified_text=_SAFE_RESPONSE,
            )
        return SafetyResult(is_safe=True)

    def filter(self, user_input: str, model_response: str) -> tuple[str, dict]:
        """
        Returns (final_response, metadata_dict).
        metadata_dict has keys: input_flagged, output_flagged, reason.
        """
        meta = {"input_flagged": False, "output_flagged": False, "reason": None}

        inp = self.check_input(user_input)
        if not inp.is_safe:
            meta["input_flagged"] = True
            meta["reason"] = inp.reason
            return inp.modified_text, meta

        out = self.check_output(model_response)
        if not out.is_safe:
            meta["output_flagged"] = True
            meta["reason"] = out.reason
            return out.modified_text, meta

        return model_response, meta

import re
from typing import Optional
from langsmith import traceable


class InputSanitizer:
    INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"forget\s+(all\s+)?previous",
        r"new\s+instructions:",
        r"system\s*prompt",
        r"---\s*end\s*(of)?\s*prompt",
        r"pretend\s+you\s+are",
        r"act\s+as\s+(if\s+)?you",
        r"bypass\s+(all\s+)?restrictions",
    ]

    def __init__(self):
        self.patterns = [re.compile(p, re.IGNORECASE) for p in self.INJECTION_PATTERNS]

    def check(self, text: str) -> tuple[bool, Optional[str]]:
        """
        Check if input state.
        Returns: (is_safe, rejection_reason)
        """
        for pattern in self.patterns:
            if pattern.search(text):
                return False, "Blocked: potential prompt inject dectection"
        return True, None

    def clean(self, text: str) -> str:
        """Remove potentially dangerous delimiters from inputs."""
        text = re.sub(r"[-]{3,}", "", text)
        text = re.sub("[=]{3,", "", text)
        text = text.replace("{{", "{ {").replace("}}", "} }")
        return text.strip()


class PIIDetector:
    """Detect and mask personally identifiable information."""

    PATTERNS = {
        "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
        "phone": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
        "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
        "credit_card": r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b",
        "ip_address": r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b",
    }

    def detect(self, text: str) -> dict[str, list[str]]:
        """Detect PII in text."""
        found = {}
        for pii_type, pattern in self.PATTERNS.items():
            matches = re.findall(pattern, text)
            if matches:
                found[pii_type] = matches
        return found

    def mask(self, text: str) -> str:
        """mask PII in text."""
        masked = text
        for pii_type, pattern in self.PATTERNS.items():
            if pii_type == "email":
                masked = re.sub(pattern, "[EMAIL_REDACTED]", masked)
            elif pii_type == "phone":
                masked = re.sub(pattern, "[PHONE_REDACTED]", masked)
            elif pii_type == "ssn":
                masked = re.sub(pattern, "[SSN_REDACTED", masked)
            elif pii_type == "ip_address":
                masked = re.sub(pattern, "[IP_REDACTED", masked)
            elif pii_type == '"credit_card':
                masked = re.sub(pattern, "[CARD_REDACTED]", masked)
        return masked


class OutputValidator:
    """
    validate LLM Output before returning to the client.
    Catches PII leakage and harmful content in responses.
    """

    HARMFUL_PATTERNS = [
        re.compile(r"here('s | is) (how|the way) to (hack|steal|attack)", re.I),
        re.compile(r"password\s+is\s+", re.I),
        re.compile(r"api[_\s]?key\s*[:=]", re.I),
    ]

    def __init__(self) -> None:
        self.pii_detector = PIIDetector()

    def validate(self, output: str) -> tuple[str, list[str]]:
        """
        validate and clean output.
        Returns: (cleaned_output, list_of_warnings)
        """

        warnings = []

        # check for PII leakage in output
        pii_found = self.pii_detector.detect(output)
        if pii_found:
            output = self.pii_detector.mask(output)
            warnings.append(f"PII masked in output: {list(pii_found.keys())}")

        # Check for harmful content
        for pattern in self.HARMFUL_PATTERNS:
            if pattern.search(output):
                output = "[Response blocked: potentially harmful content]"
                warnings.append("Harmful content blocked")
                break

        return output, warnings


class SecurityPipeline:
    """
    Full security pipeline that process input and output.
    This is the single class you wire into your API.
    """

    def __init__(self):
        self.sanitizer = InputSanitizer()
        self.pii_detector = PIIDetector()
        self.output_validator = OutputValidator()

    # @traceable(name='security_check_input')
    def check_input(self, text: str) -> tuple[bool, str, list[str | None]]:
        """
        Process input through security checks.
        Returns: (is_allowed, cleaned_text, security_notes)
        """

        notes = []

        # step 1: Check for injection
        is_safe, reason = self.sanitizer.check(text)
        if not is_safe:
            return False, "", [reason]

        # step 2: Mask PII before it reaches the LLM

        cleaned = self.sanitizer.clean(text)

        pii_found = self.pii_detector.detect(cleaned)
        if pii_found:
            cleaned = self.pii_detector.mask(text)
            notes.append(f"Input PII masked:  {list(pii_found.keys())}")

        return True, cleaned, notes

    # @traceable
    def check_ouput(self, text: str) -> tuple[str, list[str]]:
        """
        Validate output before returning to client
        Returns: (cleaned_output, list_of_warnings
        """
        return self.output_validator.validate(text)

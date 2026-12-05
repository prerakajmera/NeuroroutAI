import re
from datetime import datetime

from config import QueryContext


class InputPreprocessor:
    MATH_PATTERNS = [
        r'\d+\s*[\+\-\*\/\^]\s*\d+',
        r'\b(sin|cos|tan|log|ln|sqrt|exp)\s*\(',
        r'\b(integral|integrate|derivative|differentiate|solve|equation|simplify)\b',
        r'\b(calculate|compute|evaluate)\b.*\d',
        r'\b\d+(?:\.\d+)?\s+(times|plus|minus|divided by|multiplied by|to the power of|squared|cubed)\b',
        r'\bsquare\s+root\s+of\s+\d',
        r'[xyz]\s*[\+\-\*\/\^]\s*\d',
        r'\d+\s*[%]\s*of\b',
        r'\bx\s*\^?\s*2\b',
        r'=\s*0\b',
    ]

    CODE_PATTERNS = [
        r'```',
        r'\bdef\s+\w+\s*\(',
        r'\bclass\s+\w+',
        r'\bimport\s+\w+',
        r'\bfunction\s+\w+',
        r'\bfor\s+\w+\s+in\b',
        r'\bwhile\s+.*:',
        r'\breturn\s+',
        r'\bprint\s*\(',
        r'\bwrite\s+(a\s+|an\s+)?(code|program|script|function|class|algorithm|sql\s+query)\b',
        r'\b(python|javascript|java|c\+\+|html|css)\b',
        r'\b(select\s+.+\s+from|create\s+table|insert\s+into)\b',
        r'\b(algorithm|implement|debug|compile|fizzbuzz|binary search|linked list|factorial)\b',
    ]

    DOCUMENT_PATTERNS = [
        r'\b(document|pdf|uploaded|attachment)\b',
        r'\b(summarize|summary|extract|content)\b.*\b(document|pdf|file|text)\b',
        r'\b(what does|according to|based on)\b.*\b(document|pdf|file|report|paper)\b',
        r'\b(read|analyze|review)\b.*\b(document|pdf|file)\b',
    ]

    def process(self, raw_input: str) -> QueryContext:
        if not raw_input or not raw_input.strip():
            return QueryContext(
                raw_text=raw_input or "",
                cleaned_text="",
                word_count=0,
                has_math_expression=False,
                has_code_block=False,
                has_question_mark=False,
                has_document_reference=False,
            )

        cleaned = raw_input.strip()
        cleaned = re.sub(r'\s+', ' ', cleaned)
        lower_text = cleaned.lower()

        has_math = any(re.search(p, lower_text) for p in self.MATH_PATTERNS)
        has_code = any(re.search(p, lower_text) for p in self.CODE_PATTERNS)
        has_doc_ref = any(re.search(p, lower_text) for p in self.DOCUMENT_PATTERNS)

        return QueryContext(
            raw_text=raw_input,
            cleaned_text=cleaned,
            word_count=len(cleaned.split()),
            has_math_expression=has_math,
            has_code_block=has_code,
            has_question_mark="?" in cleaned,
            has_document_reference=has_doc_ref,
            timestamp=datetime.now(),
        )

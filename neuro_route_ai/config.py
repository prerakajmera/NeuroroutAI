import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Dict, Any
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class ComplexityLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TaskType(Enum):
    FACTUAL = "factual"
    MATH = "math"
    CODE = "code"
    DOCUMENT = "document"
    REASONING = "reasoning"
    CREATIVE = "creative"


class BudgetMode(Enum):
    ECONOMY = "economy"
    BALANCED = "balanced"
    QUALITY = "quality"


class RouteType(Enum):
    LIGHTWEIGHT = "lightweight"
    ADVANCED = "advanced"
    RAG = "rag"
    MATH_TOOL = "math_tool"
    CODE_TOOL = "code_tool"
    MULTI_MODEL = "multi_model"
    HYBRID = "hybrid"


class VerificationStrategy(Enum):
    NONE = "none"
    SELF_CHECK = "self_check"
    CROSS_MODEL = "cross_model"
    TOOL_VERIFY = "tool_verify"


class ModelTier(Enum):
    LIGHTWEIGHT = "lightweight"
    ADVANCED = "advanced"
    VERIFICATION = "verification"


@dataclass
class QueryContext:
    raw_text: str
    cleaned_text: str
    word_count: int
    has_math_expression: bool
    has_code_block: bool
    has_question_mark: bool
    has_document_reference: bool
    detected_language: str = "en"
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class ComplexityAssessment:
    level: ComplexityLevel
    task_type: TaskType
    reasoning_steps: int
    needs_retrieval: bool
    needs_math: bool
    needs_code: bool
    context_sensitivity: float
    reliability_requirement: float
    explanation: str = ""


@dataclass
class BudgetConstraints:
    max_cost_usd: float
    max_time_seconds: float
    max_retries: int
    max_escalation_tiers: int
    verification_strategy: VerificationStrategy
    top_k_retrieval: int


@dataclass
class RoutePlan:
    route_type: RouteType
    primary_model_id: str
    tools: List[str] = field(default_factory=list)
    use_rag: bool = False
    verification_strategy: VerificationStrategy = VerificationStrategy.NONE
    max_escalation_tier: ModelTier = ModelTier.LIGHTWEIGHT
    cost_budget: float = 0.01
    rationale: str = ""


@dataclass
class ModelConfig:
    model_id: str
    provider: str
    model_name: str
    tier: ModelTier
    capabilities: List[str] = field(default_factory=list)
    cost_per_1k_input_tokens: float = 0.0
    cost_per_1k_output_tokens: float = 0.0
    reference_cost_per_1k_input_tokens: float = 0.0
    reference_cost_per_1k_output_tokens: float = 0.0
    max_tokens: int = 4096
    is_available: bool = False
    avg_latency_ms: float = 0.0


@dataclass
class ModelResponse:
    text: str
    model_id: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    success: bool = True
    error: str = ""


@dataclass
class TraceEntry:
    timestamp: datetime
    component: str
    operation: str
    latency_ms: float
    tokens_in: int = 0
    tokens_out: int = 0
    estimated_cost_usd: float = 0.0
    success: bool = True
    error: str = ""
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationResult:
    passed: bool
    confidence: float
    evidence_coverage: float
    issues: List[str] = field(default_factory=list)
    recommendation: str = "ACCEPT"
    details: Dict[str, Any] = field(default_factory=dict)
    model_reported_confidence: Optional[float] = None
    verification_score: float = 0.0
    quality_assessment: str = "UNVERIFIED"
    verification_method: str = "none"

    def __post_init__(self):
        if self.verification_score == 0.0 and self.confidence > 0.0:
            self.verification_score = self.confidence
        if self.quality_assessment == "UNVERIFIED":
            if self.verification_method == "none":
                self.quality_assessment = "UNVERIFIED"
            elif not self.passed:
                self.quality_assessment = "FAILED"
            elif self.verification_score >= 0.8 and self.evidence_coverage >= 0.7:
                self.quality_assessment = "HIGH"
            elif self.verification_score >= 0.5:
                self.quality_assessment = "ACCEPTABLE"
            else:
                self.quality_assessment = "LOW"


@dataclass
class EscalationEvent:
    reason: str
    from_model: str
    to_model: str
    attempt: int
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class ExecutionResult:
    query: str
    response: str
    complexity: Optional[ComplexityAssessment] = None
    route_plan: Optional[RoutePlan] = None
    verification: Optional[VerificationResult] = None
    escalation_events: List[EscalationEvent] = field(default_factory=list)
    trace: List[TraceEntry] = field(default_factory=list)
    total_latency_ms: float = 0.0
    total_cost_usd: float = 0.0
    total_model_calls: int = 0
    total_tool_calls: int = 0
    budget_mode: BudgetMode = BudgetMode.BALANCED
    timestamp: datetime = field(default_factory=datetime.now)
    success: bool = True
    error: str = ""
    cost_source: str = "estimated"
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    sources: List[Dict[str, Any]] = field(default_factory=list)


def _safe_budget_mode(value: str) -> BudgetMode:
    try:
        return BudgetMode(value.strip().lower())
    except (ValueError, AttributeError):
        return BudgetMode.BALANCED


def _safe_int(value: str, default: int, minimum: int = 0) -> int:
    try:
        parsed = int(value)
        return max(minimum, parsed)
    except (ValueError, TypeError):
        return default


def _safe_float(value: str, default: float, minimum: float = 0.0) -> float:
    try:
        parsed = float(value)
        return max(minimum, parsed)
    except (ValueError, TypeError):
        return default


BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"
DB_PATH = DATA_DIR / "neuroroute.db"

DATA_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)
FAISS_INDEX_DIR.mkdir(exist_ok=True)

PLACEHOLDER_KEYS = {
    "gsk_your_groq_api_key_here",
    "your_gemini_api_key_here",
    "sk-your_openai_key_here",
}


def _clean_api_key(value: str) -> str:
    cleaned = (value or "").strip()
    if cleaned in PLACEHOLDER_KEYS:
        return ""
    return cleaned


def reload_env() -> None:
    global GROQ_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY
    env_file = BASE_DIR / ".env"
    parent_env_file = BASE_DIR.parent / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=True)
    elif parent_env_file.exists():
        load_dotenv(dotenv_path=parent_env_file, override=True)
    else:
        load_dotenv(override=True)
    GROQ_API_KEY = _clean_api_key(os.getenv("GROQ_API_KEY", ""))
    GEMINI_API_KEY = _clean_api_key(os.getenv("GEMINI_API_KEY", ""))
    OPENAI_API_KEY = _clean_api_key(os.getenv("OPENAI_API_KEY", ""))
    MODEL_CONFIGS["groq-llama-8b"].model_name = os.getenv("LIGHTWEIGHT_MODEL", "openai/gpt-oss-20b")
    MODEL_CONFIGS["gemini-flash"].model_name = os.getenv("ADVANCED_MODEL", "gemini-3.5-flash-lite")
    MODEL_CONFIGS["groq-llama-70b"].model_name = os.getenv("VERIFICATION_MODEL", "openai/gpt-oss-120b")


def get_api_key(provider: str) -> str:
    mapping = {
        "groq": GROQ_API_KEY,
        "gemini": GEMINI_API_KEY,
        "openai": OPENAI_API_KEY,
    }
    return mapping.get(provider.lower(), "")


GROQ_API_KEY = _clean_api_key(os.getenv("GROQ_API_KEY", ""))
GEMINI_API_KEY = _clean_api_key(os.getenv("GEMINI_API_KEY", ""))
OPENAI_API_KEY = _clean_api_key(os.getenv("OPENAI_API_KEY", ""))

DEFAULT_BUDGET_MODE = _safe_budget_mode(os.getenv("DEFAULT_BUDGET_MODE", "balanced"))
MAX_RETRIES = _safe_int(os.getenv("MAX_RETRIES", "3"), 3, 0)
MAX_ESCALATION_TIERS = _safe_int(os.getenv("MAX_ESCALATION_TIERS", "2"), 2, 0)
QUERY_TIMEOUT_SECONDS = _safe_int(os.getenv("QUERY_TIMEOUT_SECONDS", "60"), 60, 1)
MAX_COST_PER_QUERY_USD = _safe_float(os.getenv("MAX_COST_PER_QUERY_USD", "0.05"), 0.05, 0.0)

LIGHTWEIGHT_MODEL_NAME = os.getenv("LIGHTWEIGHT_MODEL", "openai/gpt-oss-20b")
ADVANCED_MODEL_NAME = os.getenv("ADVANCED_MODEL", "gemini-3.5-flash-lite")
VERIFICATION_MODEL_NAME = os.getenv("VERIFICATION_MODEL", "openai/gpt-oss-120b")

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

CHUNK_SIZE = _safe_int(os.getenv("CHUNK_SIZE", "512"), 512, 50)
CHUNK_OVERLAP = _safe_int(os.getenv("CHUNK_OVERLAP", "50"), 50, 0)
TOP_K_DEFAULT = 5

BUDGET_CONSTRAINTS = {
    BudgetMode.ECONOMY: BudgetConstraints(
        max_cost_usd=0.005,
        max_time_seconds=15,
        max_retries=1,
        max_escalation_tiers=0,
        verification_strategy=VerificationStrategy.NONE,
        top_k_retrieval=3,
    ),
    BudgetMode.BALANCED: BudgetConstraints(
        max_cost_usd=0.02,
        max_time_seconds=30,
        max_retries=2,
        max_escalation_tiers=1,
        verification_strategy=VerificationStrategy.SELF_CHECK,
        top_k_retrieval=5,
    ),
    BudgetMode.QUALITY: BudgetConstraints(
        max_cost_usd=0.05,
        max_time_seconds=60,
        max_retries=3,
        max_escalation_tiers=2,
        verification_strategy=VerificationStrategy.CROSS_MODEL,
        top_k_retrieval=8,
    ),
}

MODEL_CONFIGS = {
    "groq-llama-8b": ModelConfig(
        model_id="groq-llama-8b",
        provider="groq",
        model_name=LIGHTWEIGHT_MODEL_NAME,
        tier=ModelTier.LIGHTWEIGHT,
        capabilities=["general", "fast", "simple_reasoning"],
        cost_per_1k_input_tokens=0.0,
        cost_per_1k_output_tokens=0.0,
        reference_cost_per_1k_input_tokens=0.00005,
        reference_cost_per_1k_output_tokens=0.0001,
        max_tokens=8192,
    ),
    "gemini-flash": ModelConfig(
        model_id="gemini-flash",
        provider="gemini",
        model_name=ADVANCED_MODEL_NAME,
        tier=ModelTier.ADVANCED,
        capabilities=["reasoning", "analysis", "code", "math", "creative"],
        cost_per_1k_input_tokens=0.0,
        cost_per_1k_output_tokens=0.0,
        reference_cost_per_1k_input_tokens=0.00015,
        reference_cost_per_1k_output_tokens=0.0006,
        max_tokens=8192,
    ),
    "groq-llama-70b": ModelConfig(
        model_id="groq-llama-70b",
        provider="groq",
        model_name=VERIFICATION_MODEL_NAME,
        tier=ModelTier.VERIFICATION,
        capabilities=["verification", "reasoning", "analysis"],
        cost_per_1k_input_tokens=0.0,
        cost_per_1k_output_tokens=0.0,
        reference_cost_per_1k_input_tokens=0.00059,
        reference_cost_per_1k_output_tokens=0.00079,
        max_tokens=8192,
    ),
    "openai-gpt4o-mini": ModelConfig(
        model_id="openai-gpt4o-mini",
        provider="openai",
        model_name="gpt-4o-mini",
        tier=ModelTier.ADVANCED,
        capabilities=["reasoning", "code", "math", "creative"],
        cost_per_1k_input_tokens=0.00015,
        cost_per_1k_output_tokens=0.0006,
        reference_cost_per_1k_input_tokens=0.00015,
        reference_cost_per_1k_output_tokens=0.0006,
        max_tokens=4096,
    ),
}


def validate_config() -> List[str]:
    warnings = []
    if not get_api_key("groq") and not get_api_key("gemini") and not get_api_key("openai"):
        warnings.append("No LLM API keys are configured in environment variables.")
    if CHUNK_OVERLAP >= CHUNK_SIZE:
        warnings.append("CHUNK_OVERLAP should be smaller than CHUNK_SIZE.")
    if QUERY_TIMEOUT_SECONDS < 5:
        warnings.append("QUERY_TIMEOUT_SECONDS is very low and may cause frequent timeouts.")
    if not MODEL_CONFIGS:
        warnings.append("MODEL_CONFIGS is empty.")
    return warnings

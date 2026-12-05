import streamlit as st
from config import ComplexityLevel, RouteType


COLORS = {
    "primary": "#6366f1",
    "primary_light": "#818cf8",
    "success": "#22c55e",
    "warning": "#f59e0b",
    "danger": "#ef4444",
    "info": "#3b82f6",
    "dark": "#1e1b4b",
    "medium": "#64748b",
    "light": "#f1f5f9",
    "bg": "#0e1117",
    "card_bg": "#1a1d23",
    "border": "#2d3139",
}

COMPLEXITY_COLORS = {
    ComplexityLevel.LOW: "#22c55e",
    ComplexityLevel.MEDIUM: "#3b82f6",
    ComplexityLevel.HIGH: "#f59e0b",
    ComplexityLevel.CRITICAL: "#ef4444",
}

ROUTE_COLORS = {
    RouteType.LIGHTWEIGHT: "#22c55e",
    RouteType.ADVANCED: "#6366f1",
    RouteType.RAG: "#3b82f6",
    RouteType.MATH_TOOL: "#f59e0b",
    RouteType.CODE_TOOL: "#a855f7",
    RouteType.MULTI_MODEL: "#ef4444",
    RouteType.HYBRID: "#ec4899",
}


def setup_page_config():
    st.set_page_config(
        page_title="NeuroRoute AI",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def apply_custom_css():
    st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
    }

    .metric-card {
        background: linear-gradient(135deg, #1a1d23 0%, #21252b 100%);
        border: 1px solid #2d3139;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 0.8rem;
        position: relative;
        overflow: hidden;
    }

    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
    }

    .metric-card.primary::before { background: #6366f1; }
    .metric-card.success::before { background: #22c55e; }
    .metric-card.warning::before { background: #f59e0b; }
    .metric-card.danger::before { background: #ef4444; }
    .metric-card.info::before { background: #3b82f6; }

    .metric-title {
        font-size: 0.8rem;
        font-weight: 500;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.3rem;
    }

    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #f1f5f9;
        line-height: 1.2;
    }

    .metric-delta {
        font-size: 0.75rem;
        color: #94a3b8;
        margin-top: 0.2rem;
    }

    .badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }

    .badge-success { background: rgba(34,197,94,0.15); color: #22c55e; }
    .badge-warning { background: rgba(245,158,11,0.15); color: #f59e0b; }
    .badge-danger { background: rgba(239,68,68,0.15); color: #ef4444; }
    .badge-info { background: rgba(59,130,246,0.15); color: #3b82f6; }
    .badge-primary { background: rgba(99,102,241,0.15); color: #6366f1; }
    .badge-purple { background: rgba(168,85,247,0.15); color: #a855f7; }

    .header-container {
        margin-bottom: 1.5rem;
        padding-bottom: 1rem;
        border-bottom: 1px solid #2d3139;
    }

    .header-title {
        font-size: 1.8rem;
        font-weight: 700;
        color: #f1f5f9;
        margin-bottom: 0.3rem;
    }

    .header-subtitle {
        font-size: 0.95rem;
        color: #94a3b8;
    }

    .trace-entry {
        background: #1a1d23;
        border: 1px solid #2d3139;
        border-radius: 8px;
        padding: 0.8rem;
        margin-bottom: 0.5rem;
    }

    .stSidebar > div:first-child {
        background: linear-gradient(180deg, #1a1d23 0%, #0e1117 100%);
    }

    div[data-testid="stExpander"] {
        border: 1px solid #2d3139;
        border-radius: 8px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 1rem;
    }
</style>
    """, unsafe_allow_html=True)


def render_metric_card(title: str, value: str, delta: str = "", color: str = "primary"):
    delta_html = f'<div class="metric-delta">{delta}</div>' if delta else ""
    st.markdown(f"""
<div class="metric-card {color}">
    <div class="metric-title">{title}</div>
    <div class="metric-value">{value}</div>
    {delta_html}
</div>
    """, unsafe_allow_html=True)


def render_status_badge(text: str, status: str):
    st.markdown(f'<span class="badge badge-{status}">{text}</span>', unsafe_allow_html=True)


def render_complexity_badge(level):
    if isinstance(level, str):
        try:
            level = ComplexityLevel(level)
        except ValueError:
            st.markdown(f'<span class="badge badge-info">{level}</span>', unsafe_allow_html=True)
            return

    color_map = {
        ComplexityLevel.LOW: "success",
        ComplexityLevel.MEDIUM: "info",
        ComplexityLevel.HIGH: "warning",
        ComplexityLevel.CRITICAL: "danger",
    }
    badge_class = color_map.get(level, "info")
    st.markdown(f'<span class="badge badge-{badge_class}">{level.value.upper()}</span>', unsafe_allow_html=True)


def render_route_badge(route):
    if isinstance(route, str):
        try:
            route = RouteType(route)
        except ValueError:
            st.markdown(f'<span class="badge badge-primary">{route}</span>', unsafe_allow_html=True)
            return

    color_map = {
        RouteType.LIGHTWEIGHT: "success",
        RouteType.ADVANCED: "primary",
        RouteType.RAG: "info",
        RouteType.MATH_TOOL: "warning",
        RouteType.CODE_TOOL: "purple",
        RouteType.MULTI_MODEL: "danger",
        RouteType.HYBRID: "purple",
    }
    badge_class = color_map.get(route, "primary")
    st.markdown(f'<span class="badge badge-{badge_class}">🔀 {route.value.upper()}</span>', unsafe_allow_html=True)


def render_header(title: str, subtitle: str = ""):
    subtitle_html = f'<div class="header-subtitle">{subtitle}</div>' if subtitle else ""
    st.markdown(f"""
<div class="header-container">
    <div class="header-title">🧠 {title}</div>
    {subtitle_html}
</div>
    """, unsafe_allow_html=True)


def format_latency(ms: float) -> str:
    if ms < 1:
        return "<1ms"
    if ms < 1000:
        return f"{ms:.0f}ms"
    return f"{ms/1000:.2f}s"


def format_cost(usd: float) -> str:
    if usd == 0:
        return "$0.00"
    if usd < 0.001:
        return f"${usd:.6f}"
    return f"${usd:.4f}"

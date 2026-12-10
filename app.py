"""
Hotel Cancellation Intelligence
-------------------------------
Three-page Streamlit application:
    Home                - website-style landing page & adaptive session shortcut
    Predict             - single booking form or batch CSV upload
    Results & Insights  - unified prediction outcome, risk drivers, retention levers & batch analysis
"""

import calendar
import html
import inspect
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
APP_DIR = Path(__file__).parent
THRESHOLD_PATH = APP_DIR / "threshold.pkl"

CANCELED, NOT_CANCELED = 0, 1
STATUS_CSV = {CANCELED: "Canceled", NOT_CANCELED: "Not_Canceled"}
STATUS_UI = {CANCELED: "Canceled", NOT_CANCELED: "Not Canceled"}

ID_COLUMNS = {"booking_id"}
TARGET_COLUMN = "booking_status"

PAGE_HOME = "Home"
PAGE_PREDICT = "Predict"
PAGE_ANALYSIS = "Results & Insights"
PAGES = [PAGE_HOME, PAGE_PREDICT, PAGE_ANALYSIS]

FALLBACK_CATEGORIES = {
    "type_of_meal_plan": ["Meal Plan 1", "Meal Plan 2", "Meal Plan 3", "Not Selected"],
    "room_type_reserved": [f"Room_Type {i}" for i in range(1, 8)],
    "market_segment_type": ["Aviation", "Complementary", "Corporate", "Offline", "Online"],
}

BOOKING = "Stay & Guest Details"
PREFS = "Preferences & Channel"
EXTRA = "Additional Attributes"
FIELDS_PER_ROW = {BOOKING: 4, PREFS: 3, EXTRA: 3}

FIELD_SPECS = [
    dict(col="no_of_adults", label="Adults", kind="int", min=0, max=10, default=2,
         help="Number of adult guests.", section=BOOKING),
    dict(col="no_of_children", label="Children", kind="int", min=0, max=10, default=0,
         help="Number of child guests.", section=BOOKING),
    dict(col="no_of_weekend_nights", label="Weekend nights", kind="int", min=0, max=20, default=1,
         help="Saturday or Sunday nights.", section=BOOKING),
    dict(col="no_of_week_nights", label="Week nights", kind="int", min=0, max=50, default=2,
         help="Monday through Friday nights.", section=BOOKING),
    dict(col="lead_time", label="Lead time (days)", kind="int", min=0, max=700, default=30,
         help="Days between booking and arrival.", section=BOOKING),
    dict(col="arrival_year", label="Arrival year", kind="int", min=2017, max=2030, default=2018,
         help="Year of arrival.", section=BOOKING),
    dict(col="arrival_month", label="Arrival month", kind="int", min=1, max=12, default=6,
         help="Month of arrival (1–12).", section=BOOKING),
    dict(col="arrival_date", label="Arrival day", kind="int", min=1, max=31, default=15,
         help="Day of month (1–31).", section=BOOKING),
    dict(col="no_of_previous_cancellations", label="Prior cancellations", kind="int", min=0,
         max=50, default=0, help="Earlier bookings canceled by this guest.", section=BOOKING),
    dict(col="no_of_previous_bookings_not_canceled", label="Prior kept stays", kind="int",
         min=0, max=100, default=0, help="Earlier bookings completed by this guest.", section=BOOKING),
    dict(col="avg_price_per_room", label="Avg. room price", kind="float", min=0.0,
         max=1000.0, default=100.0, step=1.0, help="Average daily rate.", section=BOOKING),
    dict(col="no_of_special_requests", label="Special requests", kind="int", min=0, max=10,
         default=0, help="Number of special requests.", section=BOOKING),
    dict(col="type_of_meal_plan", label="Meal plan", kind="cat", default="Meal Plan 1",
         help="Selected meal plan.", section=PREFS),
    dict(col="room_type_reserved", label="Room type", kind="cat", default="Room_Type 1",
         help="Reserved room category.", section=PREFS),
    dict(col="market_segment_type", label="Market segment", kind="cat", default="Online",
         help="Booking channel.", section=PREFS),
    dict(col="required_car_parking_space", label="Car parking", kind="bool", default=0,
         help="Whether parking was requested.", section=EXTRA),
    dict(col="repeated_guest", label="Repeat guest", kind="bool", default=0,
         help="Whether the guest has stayed before.", section=EXTRA),
]
SPEC_BY_COL = {s["col"]: s for s in FIELD_SPECS}


# --------------------------------------------------------------------------
# Model Loading & Introspection
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models...")
def load_artifacts(
    preprocessor_path: str = "preprocessor.pkl",
    xgb_model_path: str = "xgb_model.json",
    threshold_path: str = str(THRESHOLD_PATH),
) -> tuple[Any, float]:
    p_path = Path(preprocessor_path)
    x_path = Path(xgb_model_path)
    t_path = Path(threshold_path)

    for path in (p_path, x_path, t_path):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: '{path.resolve()}'")

    with p_path.open("rb") as f:
        bundle = pickle.load(f)

    xgb_model = XGBClassifier()
    xgb_model.load_model(str(x_path))

    steps = list(bundle["preprocessor"].steps) + [(bundle["xgb_step_name"], xgb_model)]
    model = Pipeline(steps)

    with t_path.open("rb") as f:
        threshold = float(pickle.load(f))

    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Loaded threshold ({threshold}) is outside [0, 1].")

    return model, threshold


def get_expected_columns(model):
    cols = getattr(model, "feature_names_in_", None)
    if cols is not None:
        return [str(c) for c in cols], True
    return [s["col"] for s in FIELD_SPECS if s["section"] != EXTRA], False


def _walk_transformers(obj, found):
    from sklearn.compose import ColumnTransformer

    if isinstance(obj, Pipeline):
        for _, step in obj.steps:
            _walk_transformers(step, found)
    elif isinstance(obj, ColumnTransformer):
        for _, trans, cols in obj.transformers_:
            if isinstance(trans, str):
                continue
            enc = trans.steps[-1][1] if isinstance(trans, Pipeline) else trans
            if hasattr(enc, "categories_") and isinstance(cols, (list, tuple, np.ndarray, pd.Index)):
                for col, vals in zip(cols, enc.categories_):
                    found[str(col)] = [v.item() if hasattr(v, "item") else v for v in vals]


@st.cache_data(show_spinner=False)
def _learned_categories():
    model, _ = load_artifacts()
    found = {}
    try:
        _walk_transformers(model, found)
    except Exception:
        found = {}
    return found


def get_categories():
    learned = _learned_categories()
    return {c: learned.get(c, FALLBACK_CATEGORIES[c]) for c in FALLBACK_CATEGORIES}


# --------------------------------------------------------------------------
# Prediction & Validation Logic
# --------------------------------------------------------------------------
def predict_cancellation(model, threshold, X):
    proba = model.predict_proba(X)
    classes = list(getattr(model, "classes_", [0, 1]))
    idx = classes.index(CANCELED) if CANCELED in classes else 0
    p_cancel = proba[:, idx]
    predicted = np.where(p_cancel >= threshold, CANCELED, NOT_CANCELED)
    return p_cancel, predicted


def build_input_frame(values, columns):
    row = {}
    for col in columns:
        kind = SPEC_BY_COL[col]["kind"]
        v = values[col]
        row[col] = int(v) if kind in ("int", "bool") else float(v) if kind == "float" else v
    return pd.DataFrame([row], columns=columns)


def validate_batch(raw, columns, categories):
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    notes = []

    ignored = [c for c in df.columns if c.lower() in ID_COLUMNS or c.lower() == TARGET_COLUMN]
    extra = [c for c in df.columns if c not in columns and c not in ignored]
    if ignored:
        notes.append(f"Excluded from models features (kept in output): {', '.join(ignored)}")
    if extra:
        notes.append(f"Ignored extra columns: {', '.join(extra)}")

    missing = [c for c in columns if c not in df.columns]
    if missing:
        return dict(missing=missing, notes=notes)

    issues = pd.Series("", index=df.index)
    feats = pd.DataFrame(index=df.index)
    for col in columns:
        spec = SPEC_BY_COL[col]
        if spec["kind"] == "cat":
            bad = ~df[col].isin(categories[col])
            feats[col] = df[col]
            issues[bad] += f"{col}: unknown or missing; "
        else:
            num = pd.to_numeric(df[col], errors="coerce")
            lo, hi = (0, 1) if spec["kind"] == "bool" else (spec["min"], spec["max"])
            bad = num.isna() | (num < lo) | (num > hi)
            if spec["kind"] in ("int", "bool"):
                bad |= num.notna() & (num != num.round())
            feats[col] = num
            issues[bad] += f"{col}: expected {lo}–{hi}; "

    ok = issues == ""
    valid = feats[ok].copy()
    for col in columns:
        kind = SPEC_BY_COL[col]["kind"]
        if kind in ("int", "bool"):
            valid[col] = valid[col].astype(int)
        elif kind == "float":
            valid[col] = valid[col].astype(float)

    rejected = pd.DataFrame({"CSV Row": df.index[~ok] + 2, "Validation Issues": issues[~ok].str.rstrip("; ")})
    return dict(missing=[], notes=notes, valid=valid, original=df[ok], rejected=rejected)


def interpretation(prob, predicted, threshold):
    pct = f"{prob:.1%}"
    if predicted == CANCELED:
        text = f"Estimated cancellation risk is {pct}, flagging this reservation as likely to cancel."
    else:
        text = f"Estimated cancellation risk is {pct}, indicating this reservation is likely to be kept."
    if abs(prob - threshold) <= 0.05:
        text += " Because it sits close to the decision boundary, monitor it as a borderline booking."
    return text


def compute_local_drivers(model, threshold, booking_df, columns):
    """Estimate how each attribute of *this specific booking* shifts cancellation probability."""
    base_prob = float(predict_cancellation(model, threshold, booking_df[columns])[0][0])
    neutral_defaults = {c: SPEC_BY_COL[c]["default"] for c in columns if c in SPEC_BY_COL}

    impacts = []
    for col in columns:
        if col not in neutral_defaults:
            continue
        current_val = booking_df.iloc[0][col]
        neutral_val = neutral_defaults[col]
        if current_val == neutral_val:
            continue
        test_df = booking_df.copy()
        test_df[col] = neutral_val
        alt_prob = float(predict_cancellation(model, threshold, test_df[columns])[0][0])
        delta_pct = (base_prob - alt_prob) * 100.0
        if abs(delta_pct) >= 0.3:
            impacts.append({
                "Field": f"{SPEC_BY_COL[col]['label']} ({current_val})",
                "Delta (%)": round(delta_pct, 1),
            })

    if not impacts:
        return pd.DataFrame()
    return pd.DataFrame(impacts).sort_values("Delta (%)", key=lambda s: s.abs(), ascending=True).tail(8)


# --------------------------------------------------------------------------
# Styling: Frosted Slate & Sapphire Glass (Light & Dark)
# --------------------------------------------------------------------------
LIGHT = {
    "color-scheme": "light",
    "bg": "#EEF2F6",
    "mesh-1": "rgba(37, 99, 235, 0.11)",
    "mesh-2": "rgba(15, 23, 42, 0.06)",
    "glass": "rgba(255, 255, 255, 0.72)",
    "glass-strong": "rgba(255, 255, 255, 0.86)",
    "glass-border": "rgba(255, 255, 255, 0.75)",
    "specular": "rgba(255, 255, 255, 0.90)",
    "surface": "#FFFFFF",
    "surface-2": "rgba(226, 232, 240, 0.55)",
    "border": "rgba(15, 23, 42, 0.08)",
    "border-strong": "rgba(15, 23, 42, 0.16)",
    "row-line": "rgba(15, 23, 42, 0.06)",
    "text": "#334155",
    "muted": "#64748B",
    "heading": "#0F172A",
    "accent": "#1D4ED8",
    "blue": "#2563EB",
    "btn-grad": "linear-gradient(180deg, #1E3A8A 0%, #172554 100%)",
    "btn-grad-hover": "linear-gradient(180deg, #2563EB 0%, #1E3A8A 100%)",
    "btn-text": "#FFFFFF",
    "shadow": "0 8px 24px -6px rgba(15, 23, 42, 0.08), 0 2px 6px -1px rgba(15, 23, 42, 0.04)",
    "shadow-hover": "0 14px 32px -8px rgba(15, 23, 42, 0.12), 0 4px 10px -2px rgba(15, 23, 42, 0.05)",
    "green": "#059669", "red": "#DC2626", "amber": "#D97706",
    "green-tint": "rgba(16, 185, 129, 0.12)", "red-tint": "rgba(220, 38, 38, 0.10)",
    "green-border": "rgba(5, 150, 105, 0.25)", "red-border": "rgba(220, 38, 38, 0.25)",
    "err-bg": "rgba(254, 242, 242, 0.85)", "err-text": "#991B1B", "err-border": "#FECACA",
    "info-bg": "rgba(239, 246, 255, 0.85)", "info-text": "#1E40AF", "info-border": "#BFDBFE",
    "warn-bg": "rgba(255, 251, 235, 0.85)", "warn-text": "#92400E", "warn-border": "#FDE68A",
}

DARK = {
    "color-scheme": "dark",
    "bg": "#060B14",
    "mesh-1": "rgba(37, 99, 235, 0.18)",
    "mesh-2": "rgba(56, 189, 248, 0.08)",
    "glass": "rgba(15, 23, 42, 0.58)",
    "glass-strong": "rgba(15, 23, 42, 0.78)",
    "glass-border": "rgba(148, 163, 184, 0.14)",
    "specular": "rgba(255, 255, 255, 0.10)",
    "surface": "#0F172A",
    "surface-2": "rgba(30, 41, 59, 0.65)",
    "border": "rgba(148, 163, 184, 0.14)",
    "border-strong": "rgba(148, 163, 184, 0.26)",
    "row-line": "rgba(148, 163, 184, 0.10)",
    "text": "#CBD5E1",
    "muted": "#94A3B8",
    "heading": "#F8FAFC",
    "accent": "#60A5FA",
    "blue": "#3B82F6",
    "btn-grad": "linear-gradient(180deg, #3B82F6 0%, #1D4ED8 100%)",
    "btn-grad-hover": "linear-gradient(180deg, #60A5FA 0%, #2563EB 100%)",
    "btn-text": "#FFFFFF",
    "shadow": "0 12px 32px -8px rgba(0, 0, 0, 0.55)",
    "shadow-hover": "0 18px 40px -8px rgba(0, 0, 0, 0.70)",
    "green": "#34D399", "red": "#F87171", "amber": "#FBBF24",
    "green-tint": "rgba(16, 185, 129, 0.14)", "red-tint": "rgba(239, 68, 68, 0.14)",
    "green-border": "rgba(52, 211, 153, 0.28)", "red-border": "rgba(248, 113, 113, 0.28)",
    "err-bg": "rgba(239, 68, 68, 0.14)", "err-text": "#FCA5A5", "err-border": "rgba(248, 113, 113, 0.28)",
    "info-bg": "rgba(59, 130, 246, 0.14)", "info-text": "#93C5FD", "info-border": "rgba(96, 165, 250, 0.28)",
    "warn-bg": "rgba(245, 158, 11, 0.14)", "warn-text": "#FCD34D", "warn-border": "rgba(251, 191, 36, 0.28)",
}


def theme_mode():
    try:
        mode = st.context.theme.type
        return mode if mode in ("light", "dark") else "light"
    except Exception:
        return "light"


def _palette():
    return DARK if theme_mode() == "dark" else LIGHT


def _vars(palette):
    return "".join(f"--{k}:{v};" for k, v in palette.items() if k != "color-scheme") \
        + f"color-scheme:{palette['color-scheme']};"


def build_css():
    p_css = f":root{{{_vars(_palette())}}}"
    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');
    {p_css}

    html, body, [class*="css"], .stApp {{
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      -webkit-font-smoothing: antialiased;
    }}

    /* Ambient Slate-Blue Mesh Canvas */
    .stApp {{
      background-color: var(--bg);
      background-image:
        radial-gradient(ellipse 75% 55% at 15% -10%, var(--mesh-1), transparent 65%),
        radial-gradient(ellipse 65% 50% at 88% 10%, var(--mesh-2), transparent 60%);
      background-attachment: fixed;
      color: var(--text);
      overflow-x: hidden;
    }}
    .stApp p, .stApp li, .stApp label {{ color: var(--text); }}
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
      font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
      color: var(--heading);
      letter-spacing: -0.025em;
    }}
    .block-container {{ padding-top: 1.25rem; padding-bottom: 3.25rem; max-width: 1120px; }}
    #MainMenu, footer, div[data-testid="stToolbar"],
    section[data-testid="stSidebar"], div[data-testid="collapsedControl"] {{ display: none !important; }}
    header[data-testid="stHeader"] {{ background: transparent; }}
    .spacer {{ height: 1.1rem; }}

    /* Floating Frosted Glass Navbar */
    .st-key-topbar {{
      background: var(--glass-strong);
      backdrop-filter: blur(18px) saturate(150%);
      -webkit-backdrop-filter: blur(18px) saturate(150%);
      border: 1px solid var(--glass-border);
      border-radius: 16px;
      padding: 0.55rem 1.15rem;
      margin-bottom: 1.65rem;
      box-shadow: inset 0 1px 0 var(--specular), var(--shadow);
    }}
    .st-key-topbar div[data-testid="stHorizontalBlock"] {{ align-items: center; }}
    .brand {{ display: flex; align-items: center; gap: 0.65rem; }}
    .brand-dot {{
      width: 28px; height: 28px; border-radius: 8px;
      background: var(--btn-grad);
      color: #FFFFFF;
      display: grid; place-items: center;
      font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 0.82rem;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.28), 0 3px 8px rgba(29, 78, 216, 0.25);
    }}
    .brand-name {{
      font-family: 'Plus Jakarta Sans', sans-serif;
      font-weight: 700; font-size: 0.96rem; color: var(--heading); letter-spacing: -0.02em;
    }}

    /* Horizontal Tab Nav Buttons */
    .st-key-nav_desktop button {{
      background: transparent !important;
      border: none !important;
      border-bottom: 2px solid transparent !important;
      border-radius: 0 !important;
      padding: 0.45rem 0.25rem !important;
      box-shadow: none !important;
      transition: all 0.18s ease;
    }}
    .st-key-nav_desktop button p {{ color: var(--muted) !important; font-weight: 500 !important; font-size: 0.88rem !important; }}
    .st-key-nav_desktop button:hover p {{ color: var(--heading) !important; }}
    .st-key-nav_desktop button[kind="primary"] {{ border-bottom: 2px solid var(--accent) !important; }}
    .st-key-nav_desktop button[kind="primary"] p {{ color: var(--heading) !important; font-weight: 600 !important; }}

    /* Hide +/- Steppers on Number Inputs */
    button[data-testid="stNumberInputStepDown"],
    button[data-testid="stNumberInputStepUp"],
    div[data-testid="stNumberInputContainer"] button {{ display: none !important; }}

/* Transparent Frosted-Glass Inputs (Number Inputs + React Aria Selectboxes) */
    .stApp div[data-testid="stWidgetLabel"] p {{
      font-weight: 500; font-size: 0.81rem; color: var(--muted); margin-bottom: 0.25rem;
    }}

    /* Clear inner wrappers so nothing blocks the frosted glass */
    .stApp [data-testid="stSelectbox"] .react-aria-ComboBox,
    .stApp [data-testid="stSelectbox"] .react-aria-ComboBox > div > *,
    .stApp [data-testid="stSelectbox"] .react-aria-ComboBox input,
    .stApp [data-testid="stSelectbox"] .react-aria-ComboBox button,
    .stApp [data-testid="stNumberInput"] div[data-baseweb="input"],
    .stApp [data-testid="stNumberInput"] div[data-baseweb="base-input"],
    .stApp [data-testid="stNumberInput"] input {{
      background: transparent !important;
      background-color: transparent !important;
      border: none !important;
      box-shadow: none !important;
      color: var(--heading) !important;
      -webkit-text-fill-color: var(--heading) !important;
      font-size: 0.9rem !important;
    }}

    /* Apply identical frosted-glass finish + crisp outline to BOTH Number Inputs and Selectboxes */
    .stApp [data-testid="stNumberInput"] [data-testid="stNumberInputContainer"],
    .stApp [data-testid="stSelectbox"] .react-aria-ComboBox > div,
    .stApp [data-testid="stSelectbox"] div[data-baseweb="select"] > div {{
      background: rgba(148, 163, 184, 0.14) !important;
      background-color: rgba(148, 163, 184, 0.14) !important;
      backdrop-filter: blur(14px) saturate(160%) !important;
      -webkit-backdrop-filter: blur(14px) saturate(160%) !important;
      border: 1.5px solid rgba(148, 163, 184, 0.40) !important;
      border-radius: 10px !important;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.14) !important;
      transition: all 0.18s ease !important;
    }}

    /* Hover & Focus states */
    .stApp [data-testid="stNumberInput"] [data-testid="stNumberInputContainer"]:hover,
    .stApp [data-testid="stSelectbox"] .react-aria-ComboBox > div:hover,
    .stApp [data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover {{
      background: rgba(148, 163, 184, 0.22) !important;
      border-color: rgba(148, 163, 184, 0.68) !important;
    }}

    .stApp [data-testid="stNumberInput"] [data-testid="stNumberInputContainer"]:focus-within,
    .stApp [data-testid="stSelectbox"] .react-aria-ComboBox > div:focus-within,
    .stApp [data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within {{
      background: rgba(148, 163, 184, 0.25) !important;
      border-color: var(--accent) !important;
      box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.25) !important;
    }}

    /* Dropdown arrow icon (leaves ? help icons untouched) */
    .stApp [data-testid="stSelectbox"] .react-aria-ComboBox svg {{
      fill: var(--muted) !important;
      color: var(--muted) !important;
    }}

    /* Frosted dropdown popup menu */
    .react-aria-Popover,
    div[data-baseweb="popover"] > div {{
      background: var(--glass-strong) !important;
      backdrop-filter: blur(16px) saturate(150%) !important;
      -webkit-backdrop-filter: blur(16px) saturate(150%) !important;
      border: 1px solid rgba(148, 163, 184, 0.25) !important;
      border-radius: 10px !important;
    }}
    .react-aria-ListBox,
    [role="listbox"] {{
      background: transparent !important;
      border: none !important;
    }}
    [role="option"],
    div[data-baseweb="popover"] li,
    div[data-baseweb="popover"] li * {{ color: var(--text) !important; }}
    [role="option"]:hover,
    [role="option"][data-focused="true"],
    [role="option"][aria-selected="true"],
    div[data-baseweb="popover"] li:hover {{ background: var(--surface-2) !important; }}
        

/* Native Tabs */
    div[data-baseweb="tab-list"] {{ gap: 1.35rem; border-bottom: 1px solid var(--border); }}
    button[data-baseweb="tab"] {{ padding: 0.55rem 0.15rem; background: transparent; }}
    button[data-baseweb="tab"] p {{ color: var(--muted); font-weight: 500; font-size: 0.9rem; }}
    button[data-baseweb="tab"][aria-selected="true"] p {{ color: var(--heading); font-weight: 600; }}
    div[data-baseweb="tab-highlight"] {{ background: var(--accent); height: 2px; border-radius: 2px; }}
    div[data-baseweb="tab-border"] {{ display: none; }}

    /* Glossy Primary & Glass Secondary Buttons */
    .stApp button[kind="primary"],
    .stApp button[data-testid="stBaseButton-primary"],
    .stApp button[data-testid="stBaseButton-primaryFormSubmit"] {{
      background: var(--btn-grad);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 10px;
      padding: 0.6rem 1.25rem;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.22), 0 4px 12px -2px rgba(29, 78, 216, 0.30);
      transition: all 0.18s ease;
    }}
    .stApp button[kind="primary"] p,
    .stApp button[data-testid="stBaseButton-primary"] p,
    .stApp button[data-testid="stBaseButton-primaryFormSubmit"] p {{
      color: var(--btn-text); font-weight: 600; font-size: 0.89rem;
    }}
    .stApp button[kind="primary"]:hover,
    .stApp button[data-testid="stBaseButton-primary"]:hover,
    .stApp button[data-testid="stBaseButton-primaryFormSubmit"]:hover {{
      background: var(--btn-grad-hover);
      transform: translateY(-1px);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.28), 0 6px 16px -2px rgba(29, 78, 216, 0.38);
    }}

    .stApp button[kind="secondary"], .stApp button[data-testid="stBaseButton-secondary"] {{
      background: var(--glass);
      backdrop-filter: blur(12px);
      border: 1px solid var(--border-strong);
      border-radius: 10px;
      padding: 0.55rem 1.05rem;
      box-shadow: inset 0 1px 0 var(--specular);
      transition: all 0.15s ease;
    }}
    .stApp button[kind="secondary"] p, .stApp button[data-testid="stBaseButton-secondary"] p {{
      color: var(--heading); font-weight: 500; font-size: 0.88rem;
    }}
    .stApp button[kind="secondary"]:hover {{ background: var(--glass-strong); border-color: var(--accent); }}

    /* Hero & Headings */
    .hero-block {{ padding: 1.25rem 0 1.25rem 0; max-width: 720px; }}
    .hero-title {{
      font-family: 'Plus Jakarta Sans', sans-serif;
      font-size: clamp(1.95rem, 1.35rem + 1.8vw, 2.75rem);
      font-weight: 800; color: var(--heading); letter-spacing: -0.035em; line-height: 1.14; margin: 0;
    }}
    .hero-sub {{ font-size: 1.02rem; color: var(--muted); line-height: 1.65; margin-top: 0.9rem; }}

    .page-head {{ margin-bottom: 1.3rem; }}
    .page-title {{
      font-family: 'Plus Jakarta Sans', sans-serif;
      font-size: clamp(1.4rem, 1.1rem + 0.8vw, 1.65rem);
      font-weight: 700; color: var(--heading); letter-spacing: -0.03em; margin: 0;
    }}
    .page-sub {{ font-size: 0.9rem; color: var(--muted); margin-top: 0.25rem; }}

    .sec-title {{ font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: 0.98rem; color: var(--heading); letter-spacing: -0.015em; }}
    .sec-sub {{ font-size: 0.83rem; color: var(--muted); margin: 0.18rem 0 0.9rem 0; }}

    /* Frosted Glass Containers & Cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
      background: var(--glass);
      backdrop-filter: blur(16px) saturate(140%);
      -webkit-backdrop-filter: blur(16px) saturate(140%);
      border: 1px solid var(--glass-border) !important;
      border-radius: 16px;
      box-shadow: inset 0 1px 0 var(--specular), var(--shadow);
    }}
    div[data-testid="stForm"] {{ border: none; padding: 0; background: transparent; }}

    .bento-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(205px, 1fr)); gap: 0.9rem; }}
    .bento-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(255px, 1fr)); gap: 0.95rem; }}
    .bento-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 0.95rem; }}

    .card, .result-card {{
      background: var(--glass);
      backdrop-filter: blur(16px) saturate(140%);
      -webkit-backdrop-filter: blur(16px) saturate(140%);
      border: 1px solid var(--glass-border);
      border-radius: 16px;
      padding: 1.25rem 1.35rem;
      height: 100%;
      box-shadow: inset 0 1px 0 var(--specular), var(--shadow);
      transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }}
    .card:hover {{ transform: translateY(-2px); box-shadow: inset 0 1px 0 var(--specular), var(--shadow-hover); }}
    .result-card {{ padding: 1.55rem; }}

    .card-title {{ font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: 0.96rem; color: var(--heading); margin-bottom: 0.38rem; }}
    .card-body {{ font-size: 0.87rem; color: var(--muted); line-height: 1.58; margin: 0; }}
    .stat-label {{ font-size: 0.76rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin-bottom: 0.35rem; }}
    .stat-value {{
      font-family: 'Plus Jakarta Sans', sans-serif;
      font-size: 1.65rem; font-weight: 800; color: var(--heading);
      letter-spacing: -0.03em; font-variant-numeric: tabular-nums;
    }}
    .stat-sub {{ font-size: 0.79rem; color: var(--muted); margin-top: 0.22rem; }}

    /* Result Badges & Progress Meter */
    .badge {{ display: inline-flex; align-items: center; gap: 0.35rem; padding: 0.28rem 0.8rem; border-radius: 999px; font-weight: 600; font-size: 0.8rem; }}
    .badge-red {{ background: var(--red-tint); color: var(--red); border: 1px solid var(--red-border); }}
    .badge-green {{ background: var(--green-tint); color: var(--green); border: 1px solid var(--green-border); }}
    .big-pct {{
      font-family: 'Plus Jakarta Sans', sans-serif;
      font-size: 3.25rem; font-weight: 800; color: var(--heading);
      letter-spacing: -0.04em; line-height: 1.05; margin-top: 1rem; font-variant-numeric: tabular-nums;
    }}
    .meter {{ height: 9px; border-radius: 999px; background: var(--surface-2); overflow: hidden; margin: 1.15rem 0 0.4rem; }}
    .meter-fill {{ height: 100%; border-radius: 999px; }}
    .meter-scale {{ display: flex; justify-content: space-between; font-size: 0.74rem; color: var(--muted); margin-bottom: 1.1rem; }}

    /* Key-Value, Tables & Notices */
    .kv-group {{ font-size: 0.74rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--accent); margin: 1rem 0 0.25rem; }}
    .kv {{ display: flex; justify-content: space-between; padding: 0.45rem 0; border-bottom: 1px solid var(--row-line); font-size: 0.86rem; }}
    .kv span {{ color: var(--muted); }}
    .kv strong {{ color: var(--heading); font-weight: 600; font-variant-numeric: tabular-nums; }}

    .tbl-wrap {{
      background: var(--glass);
      backdrop-filter: blur(12px);
      border: 1px solid var(--glass-border);
      border-radius: 12px; overflow: auto; max-height: 420px;
      box-shadow: inset 0 1px 0 var(--specular);
    }}
    table.tbl {{ border-collapse: collapse; width: 100%; font-size: 0.83rem; font-variant-numeric: tabular-nums; }}
    table.tbl th {{ position: sticky; top: 0; background: var(--surface-2); color: var(--heading); text-align: left; font-weight: 600; padding: 0.65rem 0.9rem; white-space: nowrap; }}
    table.tbl td {{ color: var(--text); padding: 0.58rem 0.9rem; border-top: 1px solid var(--row-line); white-space: nowrap; }}
    .pill {{ padding: 0.16rem 0.6rem; border-radius: 999px; font-weight: 600; font-size: 0.75rem; }}
    .pill-red {{ background: var(--red-tint); color: var(--red); }}
    .pill-green {{ background: var(--green-tint); color: var(--green); }}

    .notice {{ border-radius: 10px; padding: 0.7rem 0.95rem; font-size: 0.86rem; margin: 0.5rem 0; backdrop-filter: blur(8px); }}
    .notice-error {{ background: var(--err-bg); color: var(--err-text); border: 1px solid var(--err-border); }}
    .notice-info {{ background: var(--info-bg); color: var(--info-text); border: 1px solid var(--info-border); }}
    .notice-warn {{ background: var(--warn-bg); color: var(--warn-text); border: 1px solid var(--warn-border); }}

    .empty-state {{
      border: 1px dashed var(--border-strong); border-radius: 16px;
      padding: 2.5rem 1.5rem; text-align: center; background: var(--glass); backdrop-filter: blur(12px);
    }}
    section[data-testid="stFileUploaderDropzone"] {{
      background: var(--glass); border: 1.5px dashed var(--border-strong); border-radius: 12px;
    }}

    /* Mobile Hamburger Switch */
    .st-key-nav_mobile {{ display: none; }}
    @media (max-width: 768px) {{
      .block-container {{ padding: 0.85rem 0.85rem 2.25rem; }}
      .st-key-nav_desktop {{ display: none; }}
      .st-key-nav_mobile {{ display: block; }}
      .big-pct {{ font-size: 2.6rem; }}
    }}
    </style>
    """

# --------------------------------------------------------------------------
# UI Helpers
# --------------------------------------------------------------------------
def keyed_container(key):
    try:
        return st.container(key=key)
    except TypeError:
        return st.container()


def _stretch(fn):
    try:
        if "width" in inspect.signature(fn).parameters:
            return {"width": "stretch"}
    except (TypeError, ValueError):
        pass
    return {"use_container_width": True}


def go_to(page):
    st.session_state["_goto"] = page


def page_header(title, sub=""):
    sub_html = f'<p class="page-sub">{html.escape(sub)}</p>' if sub else ""
    st.markdown(f'<div class="page-head"><h1 class="page-title">{html.escape(title)}</h1>{sub_html}</div>', unsafe_allow_html=True)


def section_header(title, sub=""):
    sub_html = f'<div class="sec-sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(f'<div class="sec-title">{html.escape(title)}</div>{sub_html}', unsafe_allow_html=True)


def notice(kind, text):
    st.markdown(f'<div class="notice notice-{kind}">{html.escape(str(text))}</div>', unsafe_allow_html=True)


def html_table(df, max_rows=100):
    body = df.head(max_rows).to_html(index=False, border=0, classes="tbl", na_rep="")
    body = body.replace("<td>Canceled</td>", '<td><span class="pill pill-red">Canceled</span></td>')
    body = body.replace("<td>Not_Canceled</td>", '<td><span class="pill pill-green">Not_Canceled</span></td>')
    st.markdown(f'<div class="tbl-wrap">{body}</div>', unsafe_allow_html=True)


def _style_fig(fig, height=320):
    p = _palette()
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=16, t=20, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=p["text"], size=12),
        xaxis=dict(gridcolor=p["border"], zerolinecolor=p["border"]),
        yaxis=dict(gridcolor=p["border"], zerolinecolor=p["border"]),
    )
    return fig


def _plot(fig, height=320):
    st.plotly_chart(_style_fig(fig, height), config={"displayModeBar": False}, **_stretch(st.plotly_chart))


# --------------------------------------------------------------------------
# Page 1: Home (Website-style landing page)
# --------------------------------------------------------------------------
def page_home():
    st.markdown(
        """
        <div class="hero-block">
            <h1 class="hero-title">Predict hotel cancellations before rooms go empty.</h1>
            <p class="hero-sub">
                Last-minute cancellations disrupt staffing, forecasting, and nightly revenue.
                Evaluate individual reservations or entire booking sheets to spot high-risk stays early
                and see which adjustments reduce cancellation risk.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    single = st.session_state.get("last_single")
    batch = st.session_state.get("last_batch")

    c1, c2, _ = st.columns([1.1, 1.3, 2.2])
    with c1:
        st.button("Start Predicting", type="primary", on_click=go_to, args=(PAGE_PREDICT,), **_stretch(st.button))
    with c2:
        if single or batch:
            st.button("View Latest Results & Insights", on_click=go_to, args=(PAGE_ANALYSIS,), **_stretch(st.button))

    # Adaptive session strip: only shown if the user has actually scored something
    if single or batch:
        st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)
        items = []
        if single:
            items.append(("Latest Single Booking", f"{STATUS_UI[single['predicted']]} · {single['probability']:.1%}", "Risk drivers & retention levers ready"))
        if batch:
            rate = (batch["n_cancel"] / len(batch["out"]) * 100) if len(batch["out"]) else 0.0
            items.append(("Latest Batch File", f"{len(batch['out']):,} scored · {rate:.1f}% at risk", f"{batch['n_cancel']:,} flagged for follow-up"))
        st.markdown(
            '<div class="bento-2">' + "".join(
                f'<div class="card"><div class="stat-label">{lbl}</div><div class="stat-value" style="font-size:1.25rem;">{val}</div>'
                f'<div class="stat-sub">{sub}</div></div>'
                for lbl, val, sub in items
            ) + '</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)
    section_header("What you can do here", "Built for both front-desk checks and revenue-team portfolio reviews.")
    st.markdown(
        """
        <div class="bento-3">
            <div class="card">
                <div class="card-title">Single Reservation Check</div>
                <p class="card-body">
                    Enter stay duration, lead time, pricing, and guest history to get an instant
                    cancellation probability and a clear verdict.
                </p>
            </div>
            <div class="card">
                <div class="card-title">Actionable Retention Levers</div>
                <p class="card-body">
                    See exactly which fields pushed a reservation's risk up—and test how concrete
                    changes like rate discounts or special requests alter the outcome.
                </p>
            </div>
            <div class="card">
                <div class="card-title">Batch Portfolio & Revenue at Risk</div>
                <p class="card-body">
                    Upload a CSV of upcoming bookings to calculate revenue at risk by channel,
                    surface a priority watchlist, and export scored results.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Page 2: Predict
# --------------------------------------------------------------------------
def render_field(spec, categories):
    key = f"in_{spec['col']}"
    kind = spec["kind"]
    if kind == "int":
        return st.number_input(spec["label"], min_value=spec["min"], max_value=spec["max"],
                               value=spec["default"], step=1, help=spec["help"], key=key)
    if kind == "float":
        return st.number_input(spec["label"], min_value=spec["min"], max_value=spec["max"],
                               value=spec["default"], step=spec["step"], format="%.2f", help=spec["help"], key=key)
    if kind == "bool":
        return st.selectbox(spec["label"], ["No", "Yes"], index=spec["default"], help=spec["help"], key=key)
    options = categories[spec["col"]]
    idx = options.index(spec["default"]) if spec["default"] in options else 0
    return st.selectbox(spec["label"], options, index=idx, help=spec["help"], key=key)


def _read_widget(spec):
    v = st.session_state[f"in_{spec['col']}"]
    return (1 if v == "Yes" else 0) if spec["kind"] == "bool" else v


def page_predict(model, threshold, columns, categories):
    page_header("Predict", "Score a single reservation or upload a CSV file for batch analysis.")

    tab_single, tab_batch = st.tabs(["Single Booking", "Batch CSV"])

    with tab_single:
        unsupported = [c for c in columns if c not in SPEC_BY_COL]
        if unsupported:
            notice("error", f"Unsupported models columns: {', '.join(unsupported)}")
        else:
            with st.form("single_form", border=False):
                for section in (BOOKING, PREFS, EXTRA):
                    specs = [s for s in FIELD_SPECS if s["section"] == section and s["col"] in columns]
                    if not specs:
                        continue
                    per_row = FIELDS_PER_ROW[section]
                    with st.container(border=True):
                        section_header(section)
                        for i in range(0, len(specs), per_row):
                            cols = st.columns(per_row)
                            for col_ui, spec in zip(cols, specs[i:i + per_row]):
                                with col_ui:
                                    render_field(spec, categories)
                submitted = st.form_submit_button("Predict & View Insights", type="primary", **_stretch(st.form_submit_button))

            if submitted:
                values = {c: _read_widget(SPEC_BY_COL[c]) for c in columns}
                y, m, d = values["arrival_year"], values["arrival_month"], values["arrival_date"]
                if d > calendar.monthrange(y, m)[1]:
                    notice("error", f"{d}/{m}/{y} is not a valid calendar date.")
                else:
                    try:
                        X = build_input_frame(values, columns)
                        p, pred = predict_cancellation(model, threshold, X)
                        st.session_state["last_single"] = dict(
                            probability=float(p[0]), predicted=int(pred[0]), threshold=threshold, inputs=X
                        )
                        st.session_state["last_kind"] = "single"
                        go_to(PAGE_ANALYSIS)
                        st.rerun()
                    except Exception as exc:
                        notice("error", f"Prediction failed: {exc}")

    with tab_batch:
        with st.container(border=True):
            section_header("Upload CSV", "Invalid or incomplete rows are skipped and reported without silent edits.")
            up = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
            template = pd.DataFrame(columns=columns).to_csv(index=False).encode("utf-8")
            st.download_button("Download CSV Template", template, "bookings_template.csv", "text/csv")

        if up is not None:
            try:
                raw = pd.read_csv(up)
            except Exception as exc:
                notice("error", f"Could not read CSV: {exc}")
                return
            if raw.empty:
                notice("error", "The uploaded CSV has no rows.")
                return

            res = validate_batch(raw, columns, categories)
            if res["missing"]:
                notice("error", "Missing required columns: " + ", ".join(res["missing"]))
                return

            for note in res["notes"]:
                notice("info", note)

            valid, original_ok, rejected = res["valid"], res["original"], res["rejected"]
            st.markdown(
                f'<div class="bento-3">'
                f'<div class="card"><div class="stat-label">Uploaded</div><div class="stat-value">{len(raw):,}</div></div>'
                f'<div class="card"><div class="stat-label">Valid Rows</div><div class="stat-value">{len(valid):,}</div></div>'
                f'<div class="card"><div class="stat-label">Skipped</div><div class="stat-value">{len(rejected):,}</div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            if len(rejected):
                with st.expander(f"View {len(rejected)} skipped row(s)"):
                    html_table(rejected)

            if not valid.empty:
                st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)
                if st.button(f"Score {len(valid):,} Booking(s) & View Insights", type="primary", **_stretch(st.button)):
                    try:
                        p, pred = predict_cancellation(model, threshold, valid[columns])
                        out = original_ok.copy()
                        out["predicted_booking_status"] = [STATUS_CSV[c] for c in pred]
                        out["cancellation_probability"] = np.round(p, 4)
                        st.session_state["last_batch"] = dict(
                            out=out, n_uploaded=len(raw), rejected=rejected, n_cancel=int((pred == CANCELED).sum())
                        )
                        st.session_state["last_kind"] = "batch"
                        go_to(PAGE_ANALYSIS)
                        st.rerun()
                    except Exception as exc:
                        notice("error", f"Batch prediction failed: {exc}")


# --------------------------------------------------------------------------
# Page 3: Unified Results & Insights
# --------------------------------------------------------------------------
def _display_val(spec, v):
    if spec["kind"] == "bool":
        return "Yes" if int(v) == 1 else "No"
    if spec["kind"] == "float":
        return f"{float(v):,.2f}"
    return html.escape(str(v))


def _render_single_analysis(model, threshold, columns, res):
    p = _palette()
    prob, pred, thr = res["probability"], res["predicted"], res["threshold"]
    booking_df = res["inputs"]
    row = booking_df.iloc[0]
    is_cancel = pred == CANCELED
    color = "var(--red)" if is_cancel else "var(--green)"
    pct = prob * 100

    # Row 1: Prediction Outcome + Local Risk Drivers
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.markdown(
            f'<div class="result-card">'
            f'<span class="badge {"badge-red" if is_cancel else "badge-green"}">● {STATUS_UI[pred]}</span>'
            f'<div class="big-pct">{pct:.1f}%</div>'
            f'<div class="stat-sub">Cancellation probability</div>'
            f'<div class="meter"><div class="meter-fill" style="width:{pct}%;background:{color}"></div></div>'
            f'<div class="meter-scale"><span>0%</span><span>100%</span></div>'
            f'<p style="font-size:0.9rem;line-height:1.6;margin:0;">{interpretation(prob, pred, thr)}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with right:
        with st.container(border=True):
            section_header(
                "Why this booking got this score",
                "Estimated probability shift caused by each attribute of this reservation.",
            )
            df_drv = compute_local_drivers(model, threshold, booking_df, columns)
            if df_drv.empty:
                notice("info", "This booking matches baseline defaults; adjust inputs to see individual risk drivers.")
            else:
                colors = [p["red"] if v > 0 else p["green"] for v in df_drv["Delta (%)"]]
                fig = go.Figure(
                    go.Bar(
                        x=df_drv["Delta (%)"],
                        y=df_drv["Field"],
                        orientation="h",
                        marker_color=colors,
                        text=[f"{v:+.1f}%" for v in df_drv["Delta (%)"]],
                        textposition="outside",
                        cliponaxis=False,
                    )
                )
                fig.add_vline(x=0, line_color=p["border-strong"], line_width=1.5)
                fig.update_layout(xaxis_title="Impact on cancellation probability (%)", yaxis_title=None)
                _plot(fig, 300)

    # Row 2: Adaptive Action Insights (changes based on risk tier)
    st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)

    if prob >= 0.75:
        # Tier 1: Very High Risk -> Revenue Protection
        with st.container(border=True):
            section_header(
                "Revenue Protection Actions",
                "At this risk level, discounts rarely prevent cancellation. Focus on protecting inventory and revenue.",
            )
            actions = [
                (
                    "Require Deposit or Pre-Authorization",
                    "Request a partial deposit or card pre-authorization to verify intent before holding the room.",
                ),
                (
                    "Send Early Re-Confirmation",
                    "Trigger an automated confirmation check 7–14 days before arrival to release the room early if plans changed.",
                ),
                (
                    "Factor Into Overbooking Buffer",
                    "Count this room toward your safe overbooking allowance for the arrival date to avoid empty inventory.",
                ),
            ]
            st.markdown(
                '<div class="bento-3">' + "".join(
                    f'<div class="card"><div class="card-title">{t}</div><p class="card-body">{b}</p></div>'
                    for t, b in actions
                ) + '</div>',
                unsafe_allow_html=True,
            )

    elif is_cancel:
        # Tier 2: Moderate / Borderline Risk (threshold to 74.9%) -> Retention Levers
        with st.container(border=True):
            section_header(
                "Retention Levers",
                "This booking is in the persuadable zone. See how concrete adjustments shift its cancellation risk.",
            )
            scenarios = []
            if "no_of_special_requests" in columns:
                s1 = booking_df.copy()
                s1["no_of_special_requests"] = min(int(s1["no_of_special_requests"].iloc[0]) + 1, 10)
                p1, c1 = predict_cancellation(model, threshold, s1[columns])
                scenarios.append(("Engage guest (+1 special request / preference)", f"{p1[0]*100:.1f}%", f"{(p1[0]-prob)*100:+.1f}%", STATUS_UI[int(c1[0])]))
            if "avg_price_per_room" in columns:
                s2 = booking_df.copy()
                s2["avg_price_per_room"] = max(float(s2["avg_price_per_room"].iloc[0]) * 0.85, 0.0)
                p2, c2 = predict_cancellation(model, threshold, s2[columns])
                scenarios.append(("Offer 15% rate adjustment / flexible perk", f"{p2[0]*100:.1f}%", f"{(p2[0]-prob)*100:+.1f}%", STATUS_UI[int(c2[0])]))
            if "lead_time" in columns:
                s3 = booking_df.copy()
                s3["lead_time"] = int(s3["lead_time"].iloc[0] // 2)
                p3, c3 = predict_cancellation(model, threshold, s3[columns])
                scenarios.append(("Re-confirm closer to arrival (half lead time)", f"{p3[0]*100:.1f}%", f"{(p3[0]-prob)*100:+.1f}%", STATUS_UI[int(c3[0])]))

            if scenarios:
                html_table(pd.DataFrame(scenarios, columns=["Action / Scenario", "New Risk", "Change", "New Outcome"]))

    else:
        # Tier 3: Low Risk / Not Canceled -> Upsell & Guest Experience
        with st.container(border=True):
            section_header(
                "Upsell & Guest Experience Opportunities",
                "This reservation is likely to be kept. Focus on maximizing stay value rather than retention.",
            )
            opps = []
            if row.get("type_of_meal_plan") == "Not Selected":
                opps.append(("Meal Plan Add-On", "No meal plan is currently attached. Offer a pre-arrival breakfast or half-board bundle."))
            else:
                opps.append(("Room Upgrade Offer", "High-confidence stay—good candidate for a paid pre-arrival room category upgrade."))

            if int(row.get("required_car_parking_space", 0)) == 0:
                opps.append(("Ancillary Services", "Offer airport transfer, late checkout, or reserved parking prior to check-in."))
            else:
                opps.append(("Seamless Arrival", "Parking is already requested—pre-assign space and send express check-in details."))

            if int(row.get("repeated_guest", 0)) == 1:
                opps.append(("Loyalty Recognition", "Returning guest with low cancellation risk. Apply repeat-guest perks to reinforce direct bookings."))
            else:
                opps.append(("Direct-Booking Conversion", "Stable first-time stay. Follow up post-checkout with a direct-booking incentive for future trips."))

            st.markdown(
                '<div class="bento-3">' + "".join(
                    f'<div class="card"><div class="card-title">{t}</div><p class="card-body">{b}</p></div>'
                    for t, b in opps
                ) + '</div>',
                unsafe_allow_html=True,
            )

    # Row 3: Collapsible Submitted Details
    st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)
    with st.expander("View submitted booking details"):
        parts = []
        for section in (BOOKING, PREFS, EXTRA):
            specs = [s for s in FIELD_SPECS if s["section"] == section and s["col"] in booking_df.columns]
            if not specs:
                continue
            parts.append(f'<div class="kv-group">{section}</div>')
            parts += [f'<div class="kv"><span>{s["label"]}</span><strong>{_display_val(s, row[s["col"]])}</strong></div>' for s in specs]
        st.markdown("".join(parts), unsafe_allow_html=True)

def _render_batch_analysis(res):
    p = _palette()
    out, rejected = res["out"], res["rejected"]
    df = out.copy()
    df["is_canceled"] = (df["predicted_booking_status"] == STATUS_CSV[CANCELED]).astype(int)

    has_rev = all(c in df.columns for c in ("avg_price_per_room", "no_of_week_nights", "no_of_weekend_nights"))
    if has_rev:
        nights = pd.to_numeric(df["no_of_week_nights"], errors="coerce").fillna(0) + pd.to_numeric(df["no_of_weekend_nights"], errors="coerce").fillna(0)
        df["est_revenue"] = pd.to_numeric(df["avg_price_per_room"], errors="coerce").fillna(0) * nights.clip(lower=1)
        total_rev = float(df["est_revenue"].sum())
        rev_at_risk = float(df.loc[df["is_canceled"] == 1, "est_revenue"].sum())
    else:
        total_rev, rev_at_risk = 0.0, 0.0

    high_risk = int((df["cancellation_probability"] >= 0.70).sum())
    cancel_rate = df["is_canceled"].mean() * 100.0

    # Row 1: KPIs
    kpis = [
        ("Batch Cancellation Rate", f"{cancel_rate:.1f}%", f"{int(df['is_canceled'].sum()):,} of {len(df):,} bookings"),
        ("High-Risk Bookings (≥70%)", f"{high_risk:,}", "Immediate follow-up recommended"),
        ("Total Batch Revenue", f"{total_rev:,.0f}" if has_rev else "—", "Estimated room revenue"),
        ("Revenue at Risk", f"{rev_at_risk:,.0f}" if has_rev else "—", f"{(rev_at_risk/total_rev*100):.1f}% of revenue" if total_rev else ""),
    ]
    st.markdown(
        '<div class="bento-4">' + "".join(
            f'<div class="card"><div class="stat-label">{lbl}</div><div class="stat-value">{val}</div>'
            f'<div class="stat-sub">{sub}</div></div>'
            for lbl, val, sub in kpis
        ) + '</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)

    # Row 2: Charts
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            section_header("Risk Tier Breakdown", "Distribution of scored bookings by cancellation risk level.")
            tiers = pd.cut(
                df["cancellation_probability"],
                bins=[-0.01, 0.40, 0.70, 1.01],
                labels=["Low (<40%)", "Moderate (40–70%)", "High (≥70%)"],
            ).value_counts().reindex(["High (≥70%)", "Moderate (40–70%)", "Low (<40%)"], fill_value=0)

            fig = go.Figure(
                go.Pie(
                    labels=tiers.index,
                    values=tiers.values,
                    hole=0.58,
                    marker_colors=[p["red"], p["amber"], p["green"]],
                    textinfo="percent+label",
                )
            )
            fig.update_layout(showlegend=False)
            _plot(fig, 290)

    with c2:
        with st.container(border=True):
            if "market_segment_type" in df.columns and has_rev:
                section_header("Revenue at Risk by Channel", "Estimated room revenue from bookings flagged as Canceled.")
                seg = (
                    df[df["is_canceled"] == 1]
                    .groupby("market_segment_type", as_index=False)["est_revenue"]
                    .sum()
                    .sort_values("est_revenue", ascending=True)
                )
                if seg.empty:
                    notice("info", "No bookings were flagged as Canceled in this batch.")
                else:
                    fig = go.Figure(
                        go.Bar(
                            x=seg["est_revenue"],
                            y=seg["market_segment_type"],
                            orientation="h",
                            marker_color=p["red"],
                            text=[f"{v:,.0f}" for v in seg["est_revenue"]],
                            textposition="outside",
                            cliponaxis=False,
                        )
                    )
                    fig.update_layout(xaxis_title="Revenue at risk", yaxis_title=None)
                    _plot(fig, 290)
            else:
                section_header("Risk Distribution", "Spread of predicted cancellation probabilities.")
                fig = go.Figure(go.Histogram(x=df["cancellation_probability"] * 100.0, nbinsx=20, marker_color=p["blue"]))
                fig.update_layout(xaxis_title="Cancellation probability (%)", yaxis_title="Bookings")
                _plot(fig, 290)

    # Row 3: Priority Watchlist
    st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        section_header("Priority Watchlist", "Top 10 highest-risk bookings in your uploaded file.")
        sort_col = "est_revenue" if has_rev else "cancellation_probability"
        top_risk = df[df["is_canceled"] == 1].sort_values(["cancellation_probability", sort_col], ascending=False).head(10).copy()
        if top_risk.empty:
            notice("info", "No high-risk cancellations detected in this batch.")
        else:
            display_cols = [c for c in ("Booking_ID", "market_segment_type", "lead_time", "avg_price_per_room", "est_revenue", "cancellation_probability", "predicted_booking_status") if c in top_risk.columns]
            top_risk["cancellation_probability"] = (top_risk["cancellation_probability"] * 100).round(1).astype(str) + "%"
            if "est_revenue" in top_risk.columns:
                top_risk["est_revenue"] = top_risk["est_revenue"].round(0).astype(int)
            html_table(top_risk[display_cols], max_rows=10)

    # Row 4: Full Predictions Preview + Download
    st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        section_header("All Scored Predictions", "Preview of the first 100 rows. Download the CSV for the full file.")
        preview = out.copy()
        preview["cancellation_probability"] = (preview["cancellation_probability"] * 100).round(1).astype(str) + "%"
        html_table(preview, max_rows=100)
        st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)
        st.download_button("Download Full Predictions CSV", out.to_csv(index=False).encode("utf-8"),
                           "hotel_predictions.csv", "text/csv", type="primary")

    if len(rejected):
        st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)
        with st.expander(f"View {len(rejected)} skipped row(s)"):
            html_table(rejected)


def page_analysis(model, threshold, columns):
    page_header("Results & Insights", "Prediction outcomes, risk drivers, and retention actions.")

    single = st.session_state.get("last_single")
    batch = st.session_state.get("last_batch")

    if not single and not batch:
        st.markdown(
            '<div class="empty-state"><div class="sec-title">No predictions yet</div>'
            '<div class="sec-sub">Run a single booking or batch CSV prediction to see results and insights here.</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)
        st.button("Go to Predict", type="primary", on_click=go_to, args=(PAGE_PREDICT,))
        return

    st.button("New Prediction", on_click=go_to, args=(PAGE_PREDICT,))
    st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)

    if single and batch:
        latest = st.session_state.get("last_kind", "single")
        if latest == "batch":
            t1, t2 = st.tabs(["Batch Portfolio", "Single Booking"])
            with t1:
                _render_batch_analysis(batch)
            with t2:
                _render_single_analysis(model, threshold, columns, single)
        else:
            t1, t2 = st.tabs(["Single Booking", "Batch Portfolio"])
            with t1:
                _render_single_analysis(model, threshold, columns, single)
            with t2:
                _render_batch_analysis(batch)
    elif batch:
        _render_batch_analysis(batch)
    else:
        _render_single_analysis(model, threshold, columns, single)


# --------------------------------------------------------------------------
# Main Entry Point
# --------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Hotel Cancellation Intelligence", page_icon="🏨", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(build_css(), unsafe_allow_html=True)

    try:
        model, threshold = load_artifacts()
    except Exception as exc:
        notice("error", f"Could not load models files: {exc}")
        st.stop()

    columns, _ = get_expected_columns(model)
    categories = get_categories()

    if "_goto" in st.session_state:
        st.session_state["current_page"] = st.session_state.pop("_goto")
    st.session_state.setdefault("current_page", PAGE_HOME)
    page = st.session_state["current_page"]

    # Top Horizontal Tab Bar (Desktop) + Hamburger Menu (Mobile)
    with keyed_container("topbar"):
        b_col, nav_col = st.columns([1.4, 2.0])
        with b_col:
            st.markdown('<div class="brand"><div class="brand-dot">H</div><div class="brand-name">Hotel Cancellation Intelligence</div></div>', unsafe_allow_html=True)
        with nav_col:
            with keyed_container("nav_desktop"):
                nav_cols = st.columns(len(PAGES))
                for col, name in zip(nav_cols, PAGES):
                    with col:
                        st.button(
                            name,
                            key=f"nav_btn_{name}",
                            type="primary" if page == name else "secondary",
                            on_click=go_to,
                            args=(name,),
                            **_stretch(st.button),
                        )
            with keyed_container("nav_mobile"):
                with st.popover("☰ Menu", **_stretch(st.popover)):
                    for name in PAGES:
                        st.button(
                            name,
                            key=f"m_nav_{name}",
                            type="primary" if page == name else "secondary",
                            on_click=go_to,
                            args=(name,),
                            **_stretch(st.button),
                        )

    if page == PAGE_HOME:
        page_home()
    elif page == PAGE_PREDICT:
        page_predict(model, threshold, columns, categories)
    else:
        page_analysis(model, threshold, columns)


if __name__ == "__main__":
    main()
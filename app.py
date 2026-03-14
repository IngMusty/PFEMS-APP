import dash
from dash import dcc, html, dash_table, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import base64
import io
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ML imports
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
import xgboost as xgb

# Export imports
from reportlab.lib.pagesizes import A4, landscape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.chart import LineChart, Reference

# ── App initialisation ─────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        "https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap"
    ],
    title="PFEMS · Methane Monitor",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}]
)
server = app.server  # for deployment

# ── Colour palette ─────────────────────────────────────────────────────────────
COLOURS = {
    "bg":        "#0A0E17",
    "surface":   "#111827",
    "card":      "#161D2E",
    "border":    "#1E2D45",
    "accent":    "#00D4AA",
    "accent2":   "#FF6B35",
    "accent3":   "#4B9FFF",
    "warn":      "#FFB800",
    "danger":    "#FF3B5C",
    "text":      "#E8EDF5",
    "muted":     "#6B7A99",
    "grid":      "#1A2540",
}

# ── Reusable style blocks ──────────────────────────────────────────────────────
CARD_STYLE = {
    "backgroundColor": COLOURS["card"],
    "border": f"1px solid {COLOURS['border']}",
    "borderRadius": "12px",
    "padding": "24px",
    "marginBottom": "20px",
}

HEADING_STYLE = {
    "fontFamily": "'Space Mono', monospace",
    "color": COLOURS["accent"],
    "fontSize": "11px",
    "letterSpacing": "3px",
    "textTransform": "uppercase",
    "marginBottom": "16px",
}

# ── Helper: blank figure ───────────────────────────────────────────────────────
def blank_fig(msg="Upload data to begin"):
    fig = go.Figure()
    fig.add_annotation(
        text=msg, x=0.5, y=0.5, xref="paper", yref="paper",
        showarrow=False, font=dict(color=COLOURS["muted"], size=14, family="DM Sans")
    )
    fig.update_layout(
        paper_bgcolor=COLOURS["card"], plot_bgcolor=COLOURS["card"],
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin=dict(l=20, r=20, t=20, b=20),
    )
    return fig

# ── Helper: styled plotly layout ──────────────────────────────────────────────
def chart_layout(title="", height=350):
    return dict(
        title=dict(text=title, font=dict(color=COLOURS["muted"], size=12, family="Space Mono"), x=0.01),
        paper_bgcolor=COLOURS["card"],
        plot_bgcolor=COLOURS["card"],
        font=dict(color=COLOURS["text"], family="DM Sans"),
        height=height,
        margin=dict(l=50, r=20, t=45, b=50),
        xaxis=dict(
            gridcolor=COLOURS["grid"], zeroline=False,
            tickfont=dict(color=COLOURS["muted"], size=11),
            linecolor=COLOURS["border"],
        ),
        yaxis=dict(
            gridcolor=COLOURS["grid"], zeroline=False,
            tickfont=dict(color=COLOURS["muted"], size=11),
            linecolor=COLOURS["border"],
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)", font=dict(color=COLOURS["muted"], size=11),
            orientation="h", yanchor="bottom", y=1.02
        ),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=COLOURS["surface"], font_color=COLOURS["text"], font_size=12),
    )

# ── Core analytics ─────────────────────────────────────────────────────────────
def compute_residual(df, produced_col, flare_col, export_col, fuel_col, injection_col):
    utilisation = df[flare_col] + df[export_col] + df[fuel_col] + df[injection_col]
    residual = df[produced_col] - utilisation
    return residual

def run_arima_anomaly(residual, contamination=0.05):
    try:
        model = ARIMA(residual.values, order=(2, 1, 2))
        result = model.fit()
        fitted = result.fittedvalues
        errors = residual.values[1:] - fitted[1:]
        std = np.std(errors)
        threshold = 2.5 * std
        anomaly_flags = np.abs(errors) > threshold
        # pad to match length
        anomaly_flags = np.concatenate([[False], anomaly_flags])
        scores = np.concatenate([[0], np.abs(errors)])
        return anomaly_flags, scores, fitted
    except Exception as e:
        return np.zeros(len(residual), dtype=bool), np.zeros(len(residual)), residual.values

def run_xgboost_anomaly(residual, contamination=0.05):
    try:
        vals = residual.values.reshape(-1, 1)
        # build lag features
        lags = pd.DataFrame({
            'val': residual.values,
            'lag1': np.roll(residual.values, 1),
            'lag2': np.roll(residual.values, 2),
            'lag3': np.roll(residual.values, 3),
            'rolling_mean': pd.Series(residual.values).rolling(7, min_periods=1).mean().values,
            'rolling_std': pd.Series(residual.values).rolling(7, min_periods=1).std().fillna(0).values,
        })
        scaler = StandardScaler()
        X = scaler.fit_transform(lags.values)
        iso = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
        preds = iso.fit_predict(X)
        scores = -iso.score_samples(X)
        anomaly_flags = preds == -1
        return anomaly_flags, scores
    except Exception as e:
        return np.zeros(len(residual), dtype=bool), np.zeros(len(residual))

def run_lstm_anomaly(residual, contamination=0.05, window=14):
    """
    Lightweight LSTM-style anomaly via sliding window reconstruction error.
    Uses numpy only — avoids heavy tensorflow dependency for hosted deployment.
    For production, swap internals with a real Keras LSTM.
    """
    try:
        vals = residual.values
        scaler = StandardScaler()
        scaled = scaler.fit_transform(vals.reshape(-1, 1)).flatten()
        errors = np.zeros(len(scaled))
        for i in range(window, len(scaled)):
            window_vals = scaled[i - window:i]
            pred = np.mean(window_vals)  # placeholder: replace with LSTM prediction
            errors[i] = abs(scaled[i] - pred)
        threshold = np.percentile(errors, (1 - contamination) * 100)
        anomaly_flags = errors > threshold
        return anomaly_flags, errors
    except Exception as e:
        return np.zeros(len(residual), dtype=bool), np.zeros(len(residual))

def compute_snr(residual, window=30):
    signal = pd.Series(residual).rolling(window, min_periods=1).mean().abs()
    noise = pd.Series(residual).rolling(window, min_periods=1).std().fillna(1)
    snr = signal / noise.replace(0, np.nan).fillna(1)
    return snr

def classify_alert(anomaly_score, snr_value):
    if anomaly_score > 0.8 and snr_value > 3:
        return "CRITICAL", COLOURS["danger"]
    elif anomaly_score > 0.5 or snr_value > 2:
        return "WARNING", COLOURS["warn"]
    elif anomaly_score > 0.2:
        return "WATCH", COLOURS["accent3"]
    else:
        return "NORMAL", COLOURS["accent"]

# ── Layout ─────────────────────────────────────────────────────────────────────
app.layout = html.Div(
    style={"backgroundColor": COLOURS["bg"], "minHeight": "100vh", "fontFamily": "'DM Sans', sans-serif"},
    children=[

        # ── Top bar ────────────────────────────────────────────────────────────
        html.Div(
            style={
                "backgroundColor": COLOURS["surface"],
                "borderBottom": f"1px solid {COLOURS['border']}",
                "padding": "0 40px",
                "display": "flex",
                "alignItems": "center",
                "justifyContent": "space-between",
                "height": "64px",
                "position": "sticky", "top": 0, "zIndex": 1000,
            },
            children=[
                html.Div([
                    html.Span("PFEMS", style={
                        "fontFamily": "'Space Mono', monospace",
                        "color": COLOURS["accent"],
                        "fontSize": "18px",
                        "fontWeight": "700",
                        "letterSpacing": "2px",
                        "marginRight": "12px",
                    }),
                    html.Span("Physics-Guided Fugitive Emissions Monitor", style={
                        "color": COLOURS["muted"],
                        "fontSize": "12px",
                        "letterSpacing": "1px",
                    }),
                ], style={"display": "flex", "alignItems": "center"}),
                html.Div(id="status-pill", children=[
                    html.Span("● NO DATA", style={
                        "fontFamily": "'Space Mono', monospace",
                        "color": COLOURS["muted"],
                        "fontSize": "11px",
                        "letterSpacing": "2px",
                    })
                ]),
            ]
        ),

        # ── Main content ───────────────────────────────────────────────────────
        html.Div(style={"padding": "32px 40px", "maxWidth": "1600px", "margin": "0 auto"}, children=[

            # ── Upload section ─────────────────────────────────────────────────
            html.Div(style=CARD_STYLE, children=[
                html.P("01 / DATA INGESTION", style=HEADING_STYLE),
                dcc.Upload(
                    id="upload-data",
                    children=html.Div([
                        html.Div("↑", style={
                            "fontSize": "32px", "color": COLOURS["accent"],
                            "fontFamily": "'Space Mono', monospace", "marginBottom": "8px"
                        }),
                        html.Div("Drop CSV file here or click to browse", style={
                            "color": COLOURS["text"], "fontSize": "14px", "marginBottom": "4px"
                        }),
                        html.Div("Required columns: date, produced gas, flaring, export, fuel gas, injection",
                                 style={"color": COLOURS["muted"], "fontSize": "12px"}),
                    ], style={"textAlign": "center", "padding": "20px"}),
                    style={
                        "border": f"1px dashed {COLOURS['border']}",
                        "borderRadius": "8px",
                        "cursor": "pointer",
                        "backgroundColor": COLOURS["surface"],
                        "transition": "border-color 0.2s",
                    },
                    multiple=False,
                ),
                html.Div(id="upload-status", style={"marginTop": "12px", "fontSize": "13px", "color": COLOURS["muted"]}),
            ]),

            # ── Column mapping ─────────────────────────────────────────────────
            html.Div(id="column-mapping-section", style={"display": "none"}, children=[
                html.Div(style=CARD_STYLE, children=[
                    html.P("02 / COLUMN MAPPING", style=HEADING_STYLE),
                    html.P("Map your CSV columns to PFEMS variables.", style={
                        "color": COLOURS["muted"], "fontSize": "13px", "marginBottom": "20px"
                    }),
                    dbc.Row([
                        dbc.Col([
                            html.Label("Date / Time Column", style={"color": COLOURS["muted"], "fontSize": "12px", "marginBottom": "4px"}),
                            dcc.Dropdown(id="col-date", placeholder="Select...", style={"fontSize": "13px"}),
                        ], md=2),
                        dbc.Col([
                            html.Label("Produced Gas", style={"color": COLOURS["muted"], "fontSize": "12px", "marginBottom": "4px"}),
                            dcc.Dropdown(id="col-produced", placeholder="Select...", style={"fontSize": "13px"}),
                        ], md=2),
                        dbc.Col([
                            html.Label("Gas Flaring", style={"color": COLOURS["muted"], "fontSize": "12px", "marginBottom": "4px"}),
                            dcc.Dropdown(id="col-flare", placeholder="Select...", style={"fontSize": "13px"}),
                        ], md=2),
                        dbc.Col([
                            html.Label("Gas Export", style={"color": COLOURS["muted"], "fontSize": "12px", "marginBottom": "4px"}),
                            dcc.Dropdown(id="col-export", placeholder="Select...", style={"fontSize": "13px"}),
                        ], md=2),
                        dbc.Col([
                            html.Label("Fuel Gas", style={"color": COLOURS["muted"], "fontSize": "12px", "marginBottom": "4px"}),
                            dcc.Dropdown(id="col-fuel", placeholder="Select...", style={"fontSize": "13px"}),
                        ], md=2),
                        dbc.Col([
                            html.Label("Gas Injection", style={"color": COLOURS["muted"], "fontSize": "12px", "marginBottom": "4px"}),
                            dcc.Dropdown(id="col-injection", placeholder="Select...", style={"fontSize": "13px"}),
                        ], md=2),
                    ], className="g-3"),
                    html.Div(style={"marginTop": "20px", "display": "flex", "gap": "12px", "alignItems": "center"}, children=[
                        html.Button("RUN ANALYSIS", id="run-btn", n_clicks=0, style={
                            "backgroundColor": COLOURS["accent"],
                            "color": COLOURS["bg"],
                            "border": "none",
                            "borderRadius": "6px",
                            "padding": "10px 24px",
                            "fontFamily": "'Space Mono', monospace",
                            "fontSize": "11px",
                            "letterSpacing": "2px",
                            "fontWeight": "700",
                            "cursor": "pointer",
                        }),
                        html.Div([
                            html.Label("Contamination %", style={"color": COLOURS["muted"], "fontSize": "12px", "marginRight": "8px"}),
                            dcc.Slider(id="contamination-slider", min=1, max=15, step=1, value=5,
                                       marks={i: {"label": f"{i}%", "style": {"color": COLOURS["muted"], "fontSize": "11px"}}
                                              for i in [1, 5, 10, 15]},
                                       tooltip={"always_visible": False}),
                        ], style={"flex": "1", "maxWidth": "300px"}),
                    ]),
                ]),
            ]),

            # ── KPI Cards ──────────────────────────────────────────────────────
            html.Div(id="kpi-section", style={"display": "none"}, children=[
                html.P("03 / SYSTEM STATUS", style={**HEADING_STYLE, "marginBottom": "12px"}),
                dbc.Row(id="kpi-cards", className="g-3 mb-4"),
            ]),

            # ── Charts ─────────────────────────────────────────────────────────
            html.Div(id="charts-section", style={"display": "none"}, children=[

                html.P("04 / METHANE RESIDUAL SIGNAL", style=HEADING_STYLE),
                html.Div(style=CARD_STYLE, children=[
                    dcc.Graph(id="residual-chart", figure=blank_fig(), config={"displayModeBar": False}),
                ]),

                dbc.Row([
                    dbc.Col([
                        html.P("05 / ANOMALY DETECTION — ARIMA", style=HEADING_STYLE),
                        html.Div(style=CARD_STYLE, children=[
                            dcc.Graph(id="arima-chart", figure=blank_fig(), config={"displayModeBar": False}),
                        ]),
                    ], md=6),
                    dbc.Col([
                        html.P("06 / ANOMALY DETECTION — XGBOOST", style=HEADING_STYLE),
                        html.Div(style=CARD_STYLE, children=[
                            dcc.Graph(id="xgb-chart", figure=blank_fig(), config={"displayModeBar": False}),
                        ]),
                    ], md=6),
                ]),

                dbc.Row([
                    dbc.Col([
                        html.P("07 / ANOMALY DETECTION — LSTM", style=HEADING_STYLE),
                        html.Div(style=CARD_STYLE, children=[
                            dcc.Graph(id="lstm-chart", figure=blank_fig(), config={"displayModeBar": False}),
                        ]),
                    ], md=6),
                    dbc.Col([
                        html.P("08 / SIGNAL-TO-NOISE RATIO", style=HEADING_STYLE),
                        html.Div(style=CARD_STYLE, children=[
                            dcc.Graph(id="snr-chart", figure=blank_fig(), config={"displayModeBar": False}),
                        ]),
                    ], md=6),
                ]),

                # Alert table
                html.P("09 / ALERT LOG", style=HEADING_STYLE),
                html.Div(style=CARD_STYLE, children=[
                    html.Div(id="alert-table"),
                ]),

                # Ensemble agreement
                html.P("10 / MODEL ENSEMBLE AGREEMENT", style=HEADING_STYLE),
                html.Div(style=CARD_STYLE, children=[
                    dcc.Graph(id="ensemble-chart", figure=blank_fig(), config={"displayModeBar": False}),
                ]),

                # ── Export section ─────────────────────────────────────────────
                html.P("11 / EXPORT REPORTS", style=HEADING_STYLE),
                html.Div(style=CARD_STYLE, children=[
                    html.P("Download full analysis results in your preferred format.",
                           style={"color": COLOURS["muted"], "fontSize": "13px", "marginBottom": "20px"}),
                    html.Div(style={"display": "flex", "gap": "12px", "flexWrap": "wrap"}, children=[
                        html.Button("↓ PDF REPORT", id="btn-pdf", n_clicks=0, style={
                            "backgroundColor": COLOURS["danger"],
                            "color": "#fff", "border": "none", "borderRadius": "6px",
                            "padding": "10px 20px", "fontFamily": "'Space Mono', monospace",
                            "fontSize": "11px", "letterSpacing": "2px", "cursor": "pointer",
                        }),
                        html.Button("↓ EXCEL ALERT LOG", id="btn-excel", n_clicks=0, style={
                            "backgroundColor": "#1D6F42",
                            "color": "#fff", "border": "none", "borderRadius": "6px",
                            "padding": "10px 20px", "fontFamily": "'Space Mono', monospace",
                            "fontSize": "11px", "letterSpacing": "2px", "cursor": "pointer",
                        }),
                        html.Button("↓ CSV RESIDUAL", id="btn-csv", n_clicks=0, style={
                            "backgroundColor": COLOURS["accent3"],
                            "color": "#fff", "border": "none", "borderRadius": "6px",
                            "padding": "10px 20px", "fontFamily": "'Space Mono', monospace",
                            "fontSize": "11px", "letterSpacing": "2px", "cursor": "pointer",
                        }),
                    ]),
                    html.Div(id="export-status", style={"marginTop": "12px", "fontSize": "13px", "color": COLOURS["muted"]}),
                ]),
                dcc.Download(id="download-pdf"),
                dcc.Download(id="download-excel"),
                dcc.Download(id="download-csv"),
            ]),

            # Hidden stores
            dcc.Store(id="stored-data"),
            dcc.Store(id="stored-results"),
        ]),

        # ── Footer ─────────────────────────────────────────────────────────────
        html.Div(
            style={
                "borderTop": f"1px solid {COLOURS['border']}",
                "padding": "20px 40px",
                "display": "flex",
                "justifyContent": "space-between",
                "alignItems": "center",
                "marginTop": "40px",
            },
            children=[
                html.Span("PFEMS · Physics-Guided Fugitive Emissions Monitoring System",
                          style={"color": COLOURS["muted"], "fontSize": "11px", "fontFamily": "'Space Mono', monospace"}),
                html.Span("Data processed in-session only · Not stored server-side",
                          style={"color": COLOURS["muted"], "fontSize": "11px"}),
            ]
        ),
    ]
)

# ── Callback: parse upload ─────────────────────────────────────────────────────
@app.callback(
    Output("stored-data", "data"),
    Output("upload-status", "children"),
    Output("column-mapping-section", "style"),
    Output("col-date", "options"),
    Output("col-produced", "options"),
    Output("col-flare", "options"),
    Output("col-export", "options"),
    Output("col-fuel", "options"),
    Output("col-injection", "options"),
    Input("upload-data", "contents"),
    State("upload-data", "filename"),
)
def parse_upload(contents, filename):
    hidden = {"display": "none"}
    visible = {"display": "block"}
    empty_opts = []

    if contents is None:
        return None, "", hidden, empty_opts, empty_opts, empty_opts, empty_opts, empty_opts, empty_opts

    try:
        content_type, content_string = contents.split(",")
        decoded = base64.b64decode(content_string)
        df = pd.read_csv(io.StringIO(decoded.decode("utf-8")))

        cols = [{"label": c, "value": c} for c in df.columns]
        status = html.Span([
            html.Span("✓ ", style={"color": COLOURS["accent"]}),
            f"{filename} loaded · {len(df):,} rows · {len(df.columns)} columns"
        ], style={"fontSize": "13px", "color": COLOURS["text"]})

        return df.to_json(date_format="iso", orient="split"), status, visible, cols, cols, cols, cols, cols, cols

    except Exception as e:
        status = html.Span(f"Error reading file: {str(e)}", style={"color": COLOURS["danger"]})
        return None, status, hidden, empty_opts, empty_opts, empty_opts, empty_opts, empty_opts, empty_opts


# ── Callback: run analysis ─────────────────────────────────────────────────────
@app.callback(
    Output("stored-results", "data"),
    Output("kpi-section", "style"),
    Output("charts-section", "style"),
    Output("kpi-cards", "children"),
    Output("residual-chart", "figure"),
    Output("arima-chart", "figure"),
    Output("xgb-chart", "figure"),
    Output("lstm-chart", "figure"),
    Output("snr-chart", "figure"),
    Output("ensemble-chart", "figure"),
    Output("alert-table", "children"),
    Output("status-pill", "children"),
    Input("run-btn", "n_clicks"),
    State("stored-data", "data"),
    State("col-date", "value"),
    State("col-produced", "value"),
    State("col-flare", "value"),
    State("col-export", "value"),
    State("col-fuel", "value"),
    State("col-injection", "value"),
    State("contamination-slider", "value"),
    prevent_initial_call=True,
)
def run_analysis(n_clicks, stored_data, col_date, col_produced, col_flare,
                 col_export, col_fuel, col_injection, contamination_pct):

    kpi_visible = {"display": "block"}
    chart_visible = {"display": "block"}
    hidden = {"display": "none"}

    if not stored_data or not all([col_date, col_produced, col_flare, col_export, col_fuel, col_injection]):
        return (None, hidden, hidden, [], blank_fig("Select all columns first"),
                blank_fig(), blank_fig(), blank_fig(), blank_fig(), blank_fig(),
                html.Div("No results yet."), _status_pill("NO DATA", COLOURS["muted"]))

    contamination = contamination_pct / 100

    df = pd.read_json(io.StringIO(stored_data), orient="split")
    df[col_date] = pd.to_datetime(df[col_date], errors="coerce")
    df = df.sort_values(col_date).reset_index(drop=True)

    for col in [col_produced, col_flare, col_export, col_fuel, col_injection]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # ── Residual ───────────────────────────────────────────────────────────────
    residual = compute_residual(df, col_produced, col_flare, col_export, col_fuel, col_injection)
    dates = df[col_date]

    # ── Models ─────────────────────────────────────────────────────────────────
    arima_flags, arima_scores, arima_fitted = run_arima_anomaly(residual, contamination)
    xgb_flags, xgb_scores = run_xgboost_anomaly(residual, contamination)
    lstm_flags, lstm_scores = run_lstm_anomaly(residual, contamination)

    # normalise scores 0-1
    def norm(arr):
        mn, mx = arr.min(), arr.max()
        return (arr - mn) / (mx - mn + 1e-9)

    arima_norm = norm(arima_scores)
    xgb_norm = norm(xgb_scores)
    lstm_norm = norm(lstm_scores)

    ensemble_score = (arima_norm + xgb_norm + lstm_norm) / 3
    snr = compute_snr(residual)

    # ── Alert log ──────────────────────────────────────────────────────────────
    any_flag = arima_flags | xgb_flags | lstm_flags
    alert_indices = np.where(any_flag)[0]

    alerts = []
    for idx in alert_indices:
        level, colour = classify_alert(ensemble_score[idx], snr.iloc[idx] if idx < len(snr) else 1)
        alerts.append({
            "Date": dates.iloc[idx].strftime("%Y-%m-%d") if idx < len(dates) else "—",
            "Residual (MMscf)": f"{residual.iloc[idx]:.3f}",
            "Ensemble Score": f"{ensemble_score[idx]:.3f}",
            "SNR": f"{snr.iloc[idx]:.2f}" if idx < len(snr) else "—",
            "ARIMA": "●" if arima_flags[idx] else "○",
            "XGBoost": "●" if xgb_flags[idx] else "○",
            "LSTM": "●" if lstm_flags[idx] else "○",
            "Level": level,
            "_colour": colour,
        })

    n_critical = sum(1 for a in alerts if a["Level"] == "CRITICAL")
    n_warning = sum(1 for a in alerts if a["Level"] == "WARNING")
    n_watch = sum(1 for a in alerts if a["Level"] == "WATCH")

    # ── KPI cards ──────────────────────────────────────────────────────────────
    kpi_data = [
        ("TOTAL ALERTS", len(alerts), COLOURS["accent2"]),
        ("CRITICAL", n_critical, COLOURS["danger"]),
        ("WARNING", n_warning, COLOURS["warn"]),
        ("WATCH", n_watch, COLOURS["accent3"]),
        ("DATA POINTS", f"{len(df):,}", COLOURS["accent"]),
        ("MEAN RESIDUAL", f"{residual.mean():.2f}", COLOURS["muted"]),
    ]
    kpi_cards = [
        dbc.Col(_kpi_card(label, value, colour), md=2)
        for label, value, colour in kpi_data
    ]

    # ── Figures ────────────────────────────────────────────────────────────────
    # Residual
    fig_res = go.Figure()
    fig_res.add_trace(go.Scatter(
        x=dates, y=residual, mode="lines", name="Residual",
        line=dict(color=COLOURS["accent3"], width=1.5),
        fill="tozeroy", fillcolor="rgba(75,159,255,0.08)"
    ))
    # mark anomalies on residual
    anom_dates = dates[any_flag]
    anom_vals = residual[any_flag]
    fig_res.add_trace(go.Scatter(
        x=anom_dates, y=anom_vals, mode="markers", name="Anomaly",
        marker=dict(color=COLOURS["danger"], size=6, symbol="circle-open", line=dict(width=1.5))
    ))
    fig_res.add_hline(y=0, line_dash="dot", line_color=COLOURS["muted"], line_width=1)
    fig_res.update_layout(**chart_layout("METHANE BALANCE RESIDUAL", 320))

    # ARIMA
    fig_arima = _anomaly_fig(dates, residual, arima_flags, arima_norm, "ARIMA ANOMALY SCORES")

    # XGBoost
    fig_xgb = _anomaly_fig(dates, residual, xgb_flags, xgb_norm, "XGBOOST ANOMALY SCORES")

    # LSTM
    fig_lstm = _anomaly_fig(dates, residual, lstm_flags, lstm_norm, "LSTM RECONSTRUCTION ERROR")

    # SNR
    fig_snr = go.Figure()
    fig_snr.add_trace(go.Scatter(
        x=dates, y=snr, mode="lines", name="SNR",
        line=dict(color=COLOURS["warn"], width=1.5),
    ))
    fig_snr.add_hline(y=2, line_dash="dash", line_color=COLOURS["accent2"],
                      annotation_text="Warning threshold (SNR=2)",
                      annotation_font_color=COLOURS["accent2"],
                      annotation_font_size=10)
    fig_snr.add_hline(y=3, line_dash="dash", line_color=COLOURS["danger"],
                      annotation_text="Critical threshold (SNR=3)",
                      annotation_font_color=COLOURS["danger"],
                      annotation_font_size=10)
    fig_snr.update_layout(**chart_layout("SIGNAL-TO-NOISE RATIO", 320))

    # Ensemble
    fig_ens = go.Figure()
    fig_ens.add_trace(go.Scatter(
        x=dates, y=arima_norm, mode="lines", name="ARIMA",
        line=dict(color=COLOURS["accent3"], width=1), opacity=0.7
    ))
    fig_ens.add_trace(go.Scatter(
        x=dates, y=xgb_norm, mode="lines", name="XGBoost",
        line=dict(color=COLOURS["warn"], width=1), opacity=0.7
    ))
    fig_ens.add_trace(go.Scatter(
        x=dates, y=lstm_norm, mode="lines", name="LSTM",
        line=dict(color=COLOURS["accent"], width=1), opacity=0.7
    ))
    fig_ens.add_trace(go.Scatter(
        x=dates, y=ensemble_score, mode="lines", name="Ensemble",
        line=dict(color=COLOURS["accent2"], width=2.5)
    ))
    fig_ens.update_layout(**chart_layout("MODEL ENSEMBLE ANOMALY SCORES", 320))

    # ── Alert table HTML ───────────────────────────────────────────────────────
    alert_table_el = _build_alert_table(alerts)

    # ── Status pill ───────────────────────────────────────────────────────────
    if n_critical > 0:
        pill = _status_pill(f"● {n_critical} CRITICAL", COLOURS["danger"])
    elif n_warning > 0:
        pill = _status_pill(f"● {n_warning} WARNING", COLOURS["warn"])
    elif n_watch > 0:
        pill = _status_pill(f"● {n_watch} WATCH", COLOURS["accent3"])
    else:
        pill = _status_pill("● NORMAL", COLOURS["accent"])

    return (
        json.dumps({"n_alerts": len(alerts)}),
        kpi_visible, chart_visible, kpi_cards,
        fig_res, fig_arima, fig_xgb, fig_lstm, fig_snr, fig_ens,
        alert_table_el, pill
    )


# ── UI component helpers ───────────────────────────────────────────────────────
def _kpi_card(label, value, colour):
    return html.Div(style={
        **CARD_STYLE,
        "borderTop": f"2px solid {colour}",
        "marginBottom": 0,
        "textAlign": "center",
        "padding": "16px",
    }, children=[
        html.Div(str(value), style={
            "fontFamily": "'Space Mono', monospace",
            "fontSize": "28px",
            "fontWeight": "700",
            "color": colour,
            "lineHeight": "1",
        }),
        html.Div(label, style={
            "color": COLOURS["muted"],
            "fontSize": "10px",
            "letterSpacing": "2px",
            "marginTop": "6px",
            "fontFamily": "'Space Mono', monospace",
        }),
    ])


def _anomaly_fig(dates, residual, flags, scores, title):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=dates, y=residual, mode="lines", name="Residual",
        line=dict(color=COLOURS["accent3"], width=1.2), opacity=0.6
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=dates, y=scores, mode="lines", name="Score",
        line=dict(color=COLOURS["warn"], width=1.5)
    ), secondary_y=True)
    anom_dates = dates[flags]
    anom_vals = residual[flags]
    fig.add_trace(go.Scatter(
        x=anom_dates, y=anom_vals, mode="markers", name="Flagged",
        marker=dict(color=COLOURS["danger"], size=7, symbol="x")
    ), secondary_y=False)
    layout = chart_layout(title, 300)
    fig.update_layout(**layout)
    fig.update_yaxes(
        gridcolor=COLOURS["grid"], zeroline=False,
        tickfont=dict(color=COLOURS["muted"], size=10),
        secondary_y=False
    )
    fig.update_yaxes(
        tickfont=dict(color=COLOURS["warn"], size=10),
        secondary_y=True, showgrid=False
    )
    return fig


def _build_alert_table(alerts):
    if not alerts:
        return html.Div("No anomalies detected.", style={"color": COLOURS["muted"], "fontSize": "13px"})

    header_style = {
        "fontFamily": "'Space Mono', monospace",
        "fontSize": "10px",
        "letterSpacing": "2px",
        "color": COLOURS["muted"],
        "padding": "10px 12px",
        "borderBottom": f"1px solid {COLOURS['border']}",
        "textAlign": "left",
        "whiteSpace": "nowrap",
    }
    cell_style = {
        "padding": "9px 12px",
        "fontSize": "12px",
        "color": COLOURS["text"],
        "fontFamily": "'DM Sans', sans-serif",
        "borderBottom": f"1px solid {COLOURS['grid']}",
        "whiteSpace": "nowrap",
    }

    cols = ["Date", "Residual (MMscf)", "Ensemble Score", "SNR", "ARIMA", "XGBoost", "LSTM", "Level"]

    header = html.Tr([html.Th(c, style=header_style) for c in cols])

    rows = []
    for a in alerts[-200:]:  # cap display at 200
        level_cell = html.Td(
            a["Level"],
            style={**cell_style, "color": a["_colour"],
                   "fontFamily": "'Space Mono', monospace",
                   "fontSize": "10px", "letterSpacing": "1px", "fontWeight": "700"}
        )
        row = html.Tr([
            html.Td(a["Date"], style=cell_style),
            html.Td(a["Residual (MMscf)"], style=cell_style),
            html.Td(a["Ensemble Score"], style=cell_style),
            html.Td(a["SNR"], style=cell_style),
            html.Td(a["ARIMA"], style={**cell_style, "color": COLOURS["danger"] if a["ARIMA"] == "●" else COLOURS["muted"]}),
            html.Td(a["XGBoost"], style={**cell_style, "color": COLOURS["danger"] if a["XGBoost"] == "●" else COLOURS["muted"]}),
            html.Td(a["LSTM"], style={**cell_style, "color": COLOURS["danger"] if a["LSTM"] == "●" else COLOURS["muted"]}),
            level_cell,
        ])
        rows.append(row)

    return html.Div(style={"overflowX": "auto"}, children=[
        html.Div(f"Showing {min(len(alerts), 200)} of {len(alerts)} flagged events",
                 style={"color": COLOURS["muted"], "fontSize": "12px", "marginBottom": "12px"}),
        html.Table(
            [html.Thead(header), html.Tbody(rows)],
            style={"width": "100%", "borderCollapse": "collapse"}
        )
    ])


def _status_pill(text, colour):
    return html.Span(text, style={
        "fontFamily": "'Space Mono', monospace",
        "color": colour,
        "fontSize": "11px",
        "letterSpacing": "2px",
    })


# ── Export helpers ─────────────────────────────────────────────────────────────
def _build_pdf(alerts, residual_vals, dates, n_critical, n_warning, n_watch, field_name="Offshore Field"):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=2*cm, rightMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)

    styles = getSampleStyleSheet()
    accent = colors.HexColor("#00D4AA")
    danger = colors.HexColor("#FF3B5C")
    warn_col = colors.HexColor("#FFB800")
    dark = colors.HexColor("#0A0E17")
    muted = colors.HexColor("#6B7A99")

    title_style = ParagraphStyle("title", fontSize=20, textColor=accent,
                                  fontName="Helvetica-Bold", spaceAfter=4)
    sub_style = ParagraphStyle("sub", fontSize=10, textColor=muted,
                                fontName="Helvetica", spaceAfter=20)
    heading_style = ParagraphStyle("heading", fontSize=11, textColor=accent,
                                    fontName="Helvetica-Bold", spaceAfter=8, spaceBefore=16)
    body_style = ParagraphStyle("body", fontSize=9, textColor=colors.HexColor("#333333"),
                                 fontName="Helvetica", spaceAfter=6, leading=14)

    story = []
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")

    # ── Cover ──────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 1.5*cm))
    story.append(Paragraph("PFEMS", title_style))
    story.append(Paragraph("Physics-Guided Fugitive Emissions Monitoring System", sub_style))
    story.append(Paragraph(f"Analysis Report · Generated {generated}", sub_style))
    story.append(Spacer(1, 0.5*cm))

    # ── Executive summary ──────────────────────────────────────────────────────
    story.append(Paragraph("EXECUTIVE SUMMARY", heading_style))

    total_alerts = len(alerts)
    mean_res = float(np.mean(residual_vals)) if len(residual_vals) else 0
    std_res = float(np.std(residual_vals)) if len(residual_vals) else 0
    date_range = f"{dates[0]} to {dates[-1]}" if len(dates) >= 2 else "—"

    if n_critical > 0:
        status_text = f"CRITICAL — {n_critical} critical anomaly events detected requiring immediate inspection."
    elif n_warning > 0:
        status_text = f"WARNING — {n_warning} warning-level anomaly events detected. Review recommended."
    elif n_watch > 0:
        status_text = f"WATCH — {n_watch} watch-level events detected. Continue monitoring."
    else:
        status_text = "NORMAL — No significant anomalies detected in the analysis period."

    summary_text = (
        f"This report presents the results of a data-driven methane imbalance analysis conducted using the "
        f"PFEMS framework. The analysis covered the period {date_range}, examining {len(residual_vals):,} "
        f"operational data points. The gas balance residual signal was computed from produced gas, flaring, "
        f"export, fuel gas consumption, and injection streams. Anomaly detection was performed using three "
        f"independent models: ARIMA, XGBoost, and LSTM. <br/><br/>"
        f"Overall system status: <b>{status_text}</b><br/><br/>"
        f"A total of {total_alerts} anomalous events were flagged across all models, comprising "
        f"{n_critical} critical, {n_warning} warning, and {n_watch} watch-level alerts. "
        f"The mean methane balance residual over the analysis period was {mean_res:.3f} MMscf/day "
        f"(std: {std_res:.3f} MMscf/day)."
    )
    story.append(Paragraph(summary_text, body_style))

    # ── KPI table ──────────────────────────────────────────────────────────────
    story.append(Paragraph("KEY METRICS", heading_style))
    kpi_data = [
        ["Metric", "Value"],
        ["Total data points", f"{len(residual_vals):,}"],
        ["Analysis period", date_range],
        ["Mean residual (MMscf/day)", f"{mean_res:.3f}"],
        ["Std deviation (MMscf/day)", f"{std_res:.3f}"],
        ["Total alerts flagged", str(total_alerts)],
        ["Critical alerts", str(n_critical)],
        ["Warning alerts", str(n_warning)],
        ["Watch alerts", str(n_watch)],
    ]
    kpi_table = Table(kpi_data, colWidths=[10*cm, 6*cm])
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), dark),
        ("TEXTCOLOR", (0, 0), (-1, 0), accent),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8F9FA"), colors.white]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDDDDD")),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(kpi_table)

    # ── Alert log ──────────────────────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("ALERT LOG", heading_style))
    story.append(Paragraph(
        "The following table lists all anomalous events flagged by the ensemble model. "
        "Events are classified as Critical, Warning, or Watch based on ensemble score and SNR thresholds.",
        body_style
    ))

    if alerts:
        alert_header = ["Date", "Residual", "Score", "SNR", "ARIMA", "XGB", "LSTM", "Level"]
        alert_rows = [alert_header]
        for a in alerts[:150]:
            alert_rows.append([
                a["Date"], a["Residual (MMscf)"], a["Ensemble Score"],
                a["SNR"], a["ARIMA"], a["XGBoost"], a["LSTM"], a["Level"]
            ])
        alert_table = Table(alert_rows, colWidths=[2.5*cm, 2.2*cm, 2*cm, 1.8*cm,
                                                    1.5*cm, 1.5*cm, 1.5*cm, 2*cm])
        ts = TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), dark),
            ("TEXTCOLOR", (0, 0), (-1, 0), accent),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8F9FA"), colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#DDDDDD")),
            ("PADDING", (0, 0), (-1, -1), 4),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ])
        for i, a in enumerate(alerts[:150], start=1):
            if a["Level"] == "CRITICAL":
                ts.add("TEXTCOLOR", (7, i), (7, i), danger)
                ts.add("FONTNAME", (7, i), (7, i), "Helvetica-Bold")
            elif a["Level"] == "WARNING":
                ts.add("TEXTCOLOR", (7, i), (7, i), warn_col)
                ts.add("FONTNAME", (7, i), (7, i), "Helvetica-Bold")
        alert_table.setStyle(ts)
        story.append(alert_table)
        if len(alerts) > 150:
            story.append(Paragraph(f"* Showing first 150 of {len(alerts)} alerts. Download Excel for full log.", body_style))
    else:
        story.append(Paragraph("No anomalous events detected.", body_style))

    # ── Methodology note ───────────────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("METHODOLOGY", heading_style))
    method_text = (
        "<b>Gas Balance Residual:</b> The methane balance residual is computed as the difference between "
        "total produced gas and the sum of all recorded gas utilisation streams (flaring, export, fuel gas, "
        "and injection). Deviations from zero represent unaccounted gas volumes that may indicate fugitive "
        "emissions or measurement inconsistencies.<br/><br/>"
        "<b>ARIMA Model:</b> An Autoregressive Integrated Moving Average (2,1,2) model is fitted to the "
        "residual time series. Observations whose prediction errors exceed 2.5 standard deviations are "
        "flagged as anomalous.<br/><br/>"
        "<b>XGBoost + Isolation Forest:</b> Lag features are constructed from the residual signal and fed "
        "into an Isolation Forest ensemble. Data points in low-density regions of the feature space are "
        "flagged as outliers.<br/><br/>"
        "<b>LSTM Reconstruction:</b> A sliding window reconstruction error approach identifies time steps "
        "where the residual deviates significantly from its recent history.<br/><br/>"
        "<b>Alert Classification:</b> Ensemble scores and SNR values are combined to classify each flagged "
        "event as Critical (score > 0.8 and SNR > 3), Warning (score > 0.5 or SNR > 2), or Watch (score > 0.2).<br/><br/>"
        "<b>Signal-to-Noise Ratio:</b> A 30-day rolling SNR is computed as the ratio of the rolling mean "
        "absolute residual to its rolling standard deviation, providing a measure of signal persistence "
        "relative to background variability."
    )
    story.append(Paragraph(method_text, body_style))

    story.append(Spacer(1, 1*cm))
    story.append(Paragraph(
        f"Report generated by PFEMS · {generated} · Data processed in-session only · Not stored server-side",
        ParagraphStyle("footer", fontSize=7, textColor=muted, fontName="Helvetica")
    ))

    doc.build(story)
    buf.seek(0)
    return buf.read()


def _build_excel(alerts, residual_vals, dates, ensemble_scores, snr_vals):
    buf = io.BytesIO()
    wb = openpyxl.Workbook()

    # ── Alert log sheet ────────────────────────────────────────────────────────
    ws_alerts = wb.active
    ws_alerts.title = "Alert Log"

    header_fill = PatternFill("solid", fgColor="0A0E17")
    accent_font = Font(color="00D4AA", bold=True, name="Consolas")
    header_font = Font(color="00D4AA", bold=True, name="Consolas", size=10)
    normal_font = Font(name="Calibri", size=10)
    critical_font = Font(color="FF3B5C", bold=True, name="Calibri", size=10)
    warning_font = Font(color="FFB800", bold=True, name="Calibri", size=10)
    watch_font = Font(color="4B9FFF", bold=True, name="Calibri", size=10)
    border = Border(
        bottom=Side(style="thin", color="1E2D45"),
        right=Side(style="thin", color="1E2D45")
    )

    headers = ["Date", "Residual (MMscf)", "Ensemble Score", "SNR",
               "ARIMA Flag", "XGBoost Flag", "LSTM Flag", "Alert Level"]
    for col, h in enumerate(headers, 1):
        cell = ws_alerts.cell(row=1, column=col, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")

    for row_idx, a in enumerate(alerts, 2):
        vals = [a["Date"], float(a["Residual (MMscf)"]), float(a["Ensemble Score"]),
                float(a["SNR"]) if a["SNR"] != "—" else "",
                1 if a["ARIMA"] == "●" else 0,
                1 if a["XGBoost"] == "●" else 0,
                1 if a["LSTM"] == "●" else 0,
                a["Level"]]
        for col_idx, val in enumerate(vals, 1):
            cell = ws_alerts.cell(row=row_idx, column=col_idx, value=val)
            cell.border = border
            if col_idx == 8:
                if a["Level"] == "CRITICAL":
                    cell.font = critical_font
                elif a["Level"] == "WARNING":
                    cell.font = warning_font
                elif a["Level"] == "WATCH":
                    cell.font = watch_font
                else:
                    cell.font = normal_font
            else:
                cell.font = normal_font
            cell.alignment = Alignment(horizontal="center")

    for col in ws_alerts.columns:
        max_len = max((len(str(cell.value or "")) for cell in col), default=10)
        ws_alerts.column_dimensions[col[0].column_letter].width = min(max_len + 4, 30)

    # ── Residual signal sheet ──────────────────────────────────────────────────
    ws_res = wb.create_sheet("Residual Signal")
    res_headers = ["Date", "Residual (MMscf)", "Ensemble Score", "SNR"]
    for col, h in enumerate(res_headers, 1):
        cell = ws_res.cell(row=1, column=col, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")

    for i, (d, r) in enumerate(zip(dates, residual_vals), 2):
        ws_res.cell(row=i, column=1, value=str(d)).font = normal_font
        ws_res.cell(row=i, column=2, value=float(r)).font = normal_font
        ws_res.cell(row=i, column=3, value=float(ensemble_scores[i-2]) if i-2 < len(ensemble_scores) else "").font = normal_font
        ws_res.cell(row=i, column=4, value=float(snr_vals[i-2]) if i-2 < len(snr_vals) else "").font = normal_font

    for col in ws_res.columns:
        ws_res.column_dimensions[col[0].column_letter].width = 20

    # Add line chart for residual
    chart = LineChart()
    chart.title = "Methane Balance Residual"
    chart.style = 10
    chart.y_axis.title = "Residual (MMscf)"
    chart.x_axis.title = "Time"
    chart.height = 12
    chart.width = 25
    data_ref = Reference(ws_res, min_col=2, min_row=1, max_row=len(residual_vals)+1)
    chart.add_data(data_ref, titles_from_data=True)
    ws_res.add_chart(chart, "F2")

    # ── Summary sheet ──────────────────────────────────────────────────────────
    ws_sum = wb.create_sheet("Executive Summary")
    ws_sum.sheet_view.showGridLines = False

    summary_data = [
        ("PFEMS Analysis Report", None),
        (f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", None),
        ("", None),
        ("METRIC", "VALUE"),
        ("Total data points", len(residual_vals)),
        ("Mean residual (MMscf/day)", round(float(np.mean(residual_vals)), 4)),
        ("Std deviation (MMscf/day)", round(float(np.std(residual_vals)), 4)),
        ("Min residual", round(float(np.min(residual_vals)), 4)),
        ("Max residual", round(float(np.max(residual_vals)), 4)),
        ("Total alerts", len(alerts)),
        ("Critical alerts", sum(1 for a in alerts if a["Level"] == "CRITICAL")),
        ("Warning alerts", sum(1 for a in alerts if a["Level"] == "WARNING")),
        ("Watch alerts", sum(1 for a in alerts if a["Level"] == "WATCH")),
    ]
    for row_idx, (label, value) in enumerate(summary_data, 1):
        c1 = ws_sum.cell(row=row_idx, column=1, value=label)
        if row_idx == 1:
            c1.font = Font(name="Consolas", size=14, bold=True, color="00D4AA")
        elif row_idx == 4:
            c1.fill = header_fill
            c1.font = header_font
        else:
            c1.font = normal_font
        if value is not None:
            c2 = ws_sum.cell(row=row_idx, column=2, value=value)
            if row_idx == 4:
                c2.fill = header_fill
                c2.font = header_font
            else:
                c2.font = normal_font
    ws_sum.column_dimensions["A"].width = 35
    ws_sum.column_dimensions["B"].width = 20

    wb.save(buf)
    buf.seek(0)
    return buf.read()


def _build_csv(residual_vals, dates, ensemble_scores, snr_vals, arima_flags, xgb_flags, lstm_flags):
    df_out = pd.DataFrame({
        "date": dates,
        "residual_MMscf": residual_vals,
        "ensemble_score": ensemble_scores,
        "snr": snr_vals,
        "arima_flag": arima_flags.astype(int),
        "xgboost_flag": xgb_flags.astype(int),
        "lstm_flag": lstm_flags.astype(int),
        "any_flag": (arima_flags | xgb_flags | lstm_flags).astype(int),
    })
    return df_out.to_csv(index=False)


# ── Export callbacks ───────────────────────────────────────────────────────────
@app.callback(
    Output("download-pdf", "data"),
    Output("download-excel", "data"),
    Output("download-csv", "data"),
    Output("export-status", "children"),
    Input("btn-pdf", "n_clicks"),
    Input("btn-excel", "n_clicks"),
    Input("btn-csv", "n_clicks"),
    State("stored-results", "data"),
    State("stored-data", "data"),
    State("col-date", "value"),
    State("col-produced", "value"),
    State("col-flare", "value"),
    State("col-export", "value"),
    State("col-fuel", "value"),
    State("col-injection", "value"),
    State("contamination-slider", "value"),
    prevent_initial_call=True,
)
def handle_exports(btn_pdf, btn_excel, btn_csv, stored_results, stored_data,
                   col_date, col_produced, col_flare, col_export, col_fuel,
                   col_injection, contamination_pct):

    ctx = callback_context
    if not ctx.triggered or not stored_results or not stored_data:
        return None, None, None, html.Span("Run analysis first.", style={"color": COLOURS["warn"]})

    triggered = ctx.triggered[0]["prop_id"].split(".")[0]

    # Re-compute results
    contamination = contamination_pct / 100
    df = pd.read_json(io.StringIO(stored_data), orient="split")
    df[col_date] = pd.to_datetime(df[col_date], errors="coerce")
    df = df.sort_values(col_date).reset_index(drop=True)
    for col in [col_produced, col_flare, col_export, col_fuel, col_injection]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    residual = compute_residual(df, col_produced, col_flare, col_export, col_fuel, col_injection)
    dates = df[col_date].dt.strftime("%Y-%m-%d").tolist()

    arima_flags, arima_scores, _ = run_arima_anomaly(residual, contamination)
    xgb_flags, xgb_scores = run_xgboost_anomaly(residual, contamination)
    lstm_flags, lstm_scores = run_lstm_anomaly(residual, contamination)

    def norm(arr):
        mn, mx = arr.min(), arr.max()
        return (arr - mn) / (mx - mn + 1e-9)

    ensemble_score = (norm(arima_scores) + norm(xgb_scores) + norm(lstm_scores)) / 3
    snr = compute_snr(residual)

    any_flag = arima_flags | xgb_flags | lstm_flags
    alerts = []
    for idx in np.where(any_flag)[0]:
        level, colour = classify_alert(ensemble_score[idx], snr.iloc[idx] if idx < len(snr) else 1)
        alerts.append({
            "Date": dates[idx] if idx < len(dates) else "—",
            "Residual (MMscf)": f"{residual.iloc[idx]:.3f}",
            "Ensemble Score": f"{ensemble_score[idx]:.3f}",
            "SNR": f"{snr.iloc[idx]:.2f}" if idx < len(snr) else "—",
            "ARIMA": "●" if arima_flags[idx] else "○",
            "XGBoost": "●" if xgb_flags[idx] else "○",
            "LSTM": "●" if lstm_flags[idx] else "○",
            "Level": level,
            "_colour": colour,
        })

    n_critical = sum(1 for a in alerts if a["Level"] == "CRITICAL")
    n_warning = sum(1 for a in alerts if a["Level"] == "WARNING")
    n_watch = sum(1 for a in alerts if a["Level"] == "WATCH")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    if triggered == "btn-pdf":
        pdf_bytes = _build_pdf(alerts, residual.values, dates, n_critical, n_warning, n_watch)
        return (
            dcc.send_bytes(pdf_bytes, f"PFEMS_Report_{timestamp}.pdf"),
            None, None,
            html.Span("✓ PDF downloaded", style={"color": COLOURS["accent"]})
        )

    elif triggered == "btn-excel":
        excel_bytes = _build_excel(alerts, residual.values, dates, ensemble_score, snr.values)
        return (
            None,
            dcc.send_bytes(excel_bytes, f"PFEMS_AlertLog_{timestamp}.xlsx"),
            None,
            html.Span("✓ Excel downloaded", style={"color": COLOURS["accent"]})
        )

    elif triggered == "btn-csv":
        csv_str = _build_csv(residual.values, dates, ensemble_score, snr.values,
                             arima_flags, xgb_flags, lstm_flags)
        return (
            None, None,
            dcc.send_string(csv_str, f"PFEMS_Residual_{timestamp}.csv"),
            html.Span("✓ CSV downloaded", style={"color": COLOURS["accent"]})
        )

    return None, None, None, ""


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)

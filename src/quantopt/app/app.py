# Options Quant Toolkit — Desktop Application

import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QGroupBox, QFormLayout, QDoubleSpinBox, QPushButton,
    QTableWidget, QTableWidgetItem, QHeaderView, QLabel, QStatusBar,
    QMessageBox, QMenu, QSplitter, QLineEdit, QGridLayout,
    QSizePolicy, QFrame, QScrollArea, QTextEdit,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QAction, QPalette, QColor

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
import matplotlib
matplotlib.use("QtAgg")
matplotlib.rcParams.update({
    "figure.facecolor":  "#1B1F26",
    "axes.facecolor":    "#1B1F26",
    "axes.edgecolor":    "#2D3545",
    "axes.labelcolor":   "#C0C8D4",
    "axes.titlecolor":   "#E0E6ED",
    "axes.labelpad":     6,
    "axes.titlepad":     10,
    "xtick.color":       "#7A8496",
    "ytick.color":       "#7A8496",
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "axes.labelsize":    10,
    "axes.titlesize":    11,
    "text.color":        "#E0E6ED",
    "legend.facecolor":  "#262B36",
    "legend.edgecolor":  "#2D3545",
    "legend.fontsize":   9,
    "grid.color":        "#2D3545",
    "grid.alpha":        0.4,
    "figure.constrained_layout.use": True,
})

from quantopt.models.black_scholes import bsm_price, implied_vol
from quantopt.models.binomial import crr_binomial
from quantopt.models.monte_carlo import mc_european
from quantopt.models.fourier import carr_madan_price
from quantopt.greeks.analytical import all_greeks
from quantopt.volatility.garch import ewma_vol, garch11_vol
from quantopt.risk.var import var_historical, es_historical, var_parametric
from quantopt.risk.hedging import delta_hedge_simulation
from quantopt.data.market_data import get_spot_history, get_option_chain

# ── Palette ─────────────────────────────────────────────────────────────────
DARK = QPalette()
for role, color in [
    (QPalette.ColorRole.Window,     QColor(14, 17, 23)),
    (QPalette.ColorRole.WindowText, QColor(224, 230, 237)),
    (QPalette.ColorRole.Base,       QColor(27, 31, 38)),
    (QPalette.ColorRole.Text,       QColor(224, 230, 237)),
    (QPalette.ColorRole.Button,     QColor(38, 43, 54)),
    (QPalette.ColorRole.ButtonText, QColor(224, 230, 237)),
    (QPalette.ColorRole.Highlight,  QColor(68, 138, 255)),
]:
    DARK.setColor(role, color)

MONO = QFont("Consolas", 9)

# Colors
C_CALL   = "#00C896"
C_PUT    = "#FF5C5C"
C_ACCENT = "#4D94FF"
C_WARN   = "#FFD060"
C_PURPLE = "#C77DFF"
C_BG     = "#1B1F26"
C_CARD   = "#1E2330"
C_BORDER = "#2D3545"
C_TEXT   = "#E0E6ED"
C_MUTED  = "#9AA4B8"
C_DIM    = "#5C6880"

# Single source of truth for card QGroupBox — overrides global margin-top/padding-top
CARD_CSS = f"""
    QGroupBox {{
        background: {C_CARD};
        border: 1px solid {C_BORDER};
        border-radius: 10px;
        margin-top: 0px;
        padding: 14px 16px 12px 16px;
    }}
"""

STYLES = f"""
QMainWindow  {{ background: #0E1117; }}

QTabWidget::pane {{
    background: {C_BG};
    border: 1px solid {C_BORDER};
    border-radius: 4px;
}}
QTabBar::tab {{
    background: {C_BG};
    color: {C_MUTED};
    padding: 9px 20px;
    margin-right: 2px;
    border-radius: 4px 4px 0 0;
    font-size: 12px;
    font-weight: 500;
}}
QTabBar::tab:selected {{
    background: #262B36;
    color: {C_TEXT};
    border-bottom: 2px solid {C_ACCENT};
}}
QTabBar::tab:hover:!selected {{ background: #222832; color: {C_TEXT}; }}

/* Named QGroupBox (sections with titles) */
QGroupBox {{
    color: {C_TEXT};
    border: 1px solid {C_BORDER};
    border-radius: 6px;
    margin-top: 16px;
    padding-top: 20px;
    font-weight: 600;
    font-size: 12px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 6px;
    color: {C_MUTED};
}}

QDoubleSpinBox, QLineEdit {{
    background: #262B36;
    color: {C_TEXT};
    border: 1px solid {C_BORDER};
    border-radius: 5px;
    padding: 6px 10px;
    min-height: 32px;
    font-size: 13px;
    selection-background-color: {C_ACCENT};
}}
QDoubleSpinBox:focus, QLineEdit:focus {{
    border-color: {C_ACCENT};
}}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    width: 18px;
    border-left: 1px solid {C_BORDER};
}}

QPushButton {{
    background: {C_ACCENT};
    color: white;
    border: none;
    border-radius: 5px;
    padding: 8px 20px;
    font-weight: 700;
    min-height: 36px;
    font-size: 13px;
}}
QPushButton:hover   {{ background: #6AA3FF; }}
QPushButton:pressed {{ background: #3570CC; }}
QPushButton[secondary="true"] {{
    background: #2D3545;
    color: {C_MUTED};
    font-weight: 600;
}}
QPushButton[secondary="true"]:hover {{ background: #363E50; color: {C_TEXT}; }}

QTableWidget {{
    background: {C_BG};
    color: {C_TEXT};
    border: 1px solid {C_BORDER};
    gridline-color: #232935;
    border-radius: 5px;
    font-size: 11px;
    alternate-background-color: #1E2330;
}}
QTableWidget::item          {{ padding: 5px 12px; }}
QTableWidget::item:selected {{ background: #2A3550; color: {C_TEXT}; }}
QHeaderView::section {{
    background: #232935;
    color: {C_MUTED};
    border: none;
    border-right: 1px solid {C_BORDER};
    padding: 7px 12px;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.5px;
}}
QHeaderView::section:last {{ border-right: none; }}

QLabel   {{ color: {C_TEXT}; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{
    background: #1B1F26;
    width: 8px;
    border-radius: 4px;
}}
QScrollBar::handle:vertical {{
    background: #2D3545;
    border-radius: 4px;
    min-height: 20px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}

QStatusBar {{
    background: {C_BG};
    color: {C_DIM};
    border-top: 1px solid {C_BORDER};
    font-size: 11px;
    padding: 2px 8px;
}}
QMenuBar {{
    background: {C_BG};
    color: {C_MUTED};
    border-bottom: 1px solid {C_BORDER};
    font-size: 12px;
    padding: 2px;
}}
QMenuBar::item:selected {{ background: #262B36; color: {C_TEXT}; border-radius: 3px; }}
QMenu {{
    background: #1B1F26;
    color: {C_TEXT};
    border: 1px solid {C_BORDER};
    border-radius: 6px;
    padding: 4px;
}}
QMenu::item {{ padding: 6px 18px; border-radius: 4px; }}
QMenu::item:selected {{ background: {C_ACCENT}; }}

QSplitter::handle {{ background: {C_BORDER}; width: 1px; }}

QTextEdit#log_widget {{
    background: #12161D;
    color: {C_MUTED};
    border: 1px solid {C_BORDER};
    border-radius: 5px;
    font-family: Consolas;
    font-size: 9px;
    padding: 4px;
    selection-background-color: #2A3550;
}}
"""


# ── Log widget ────────────────────────────────────────────────────────────────

_LOG_COLORS = {
    "INFO":    C_MUTED,
    "OK":      C_CALL,
    "FETCH":   C_ACCENT,
    "COMPUTE": C_PURPLE,
    "GARCH":   C_WARN,
    "RISK":    "#FF8A65",
    "WARN":    C_WARN,
    "ERROR":   C_PUT,
}


class LogWidget(QTextEdit):
    """Scrollable read-only activity log with color-coded entries."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("log_widget")
        self.setReadOnly(True)
        self.setFont(QFont("Consolas", 8))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def push(self, msg: str, level: str = "INFO") -> None:
        color = _LOG_COLORS.get(level, C_MUTED)
        ts = datetime.now().strftime("%H:%M:%S")
        # Escape HTML special chars
        safe = (msg.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        html = (
            f'<span style="color:{C_DIM}">{ts}</span>&nbsp;'
            f'<span style="color:{color}">{safe}</span>'
        )
        self.append(html)
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())
        QApplication.processEvents()

    def separator(self) -> None:
        self.append(f'<span style="color:{C_BORDER}">{"─" * 36}</span>')
        QApplication.processEvents()


# ── Helpers ──────────────────────────────────────────────────────────────────

def _sep() -> QFrame:
    f = QFrame()
    f.setFrameShape(QFrame.Shape.HLine)
    f.setStyleSheet(f"color: {C_BORDER}; margin: 2px 0;")
    return f


def _lbl(text: str, size: int = 11, color: str = C_MUTED, bold: bool = False) -> QLabel:
    w = weight = "700" if bold else "400"
    l = QLabel(text)
    l.setStyleSheet(f"color: {color}; font-size: {size}px; font-weight: {w}; border: none;")
    return l


def _make_card(title: str, value: str, color: str, subtitle: str = "",
               value_px: int = 22) -> QGroupBox:
    """Metric card — value never clipped (margin-top reset, layout padded)."""
    card = QGroupBox()
    card.setStyleSheet(CARD_CSS)
    card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    card.setMinimumHeight(100)

    lay = QVBoxLayout(card)
    lay.setSpacing(3)
    lay.setContentsMargins(14, 10, 14, 10)

    t = QLabel(title)
    t.setStyleSheet(f"color: {C_MUTED}; font-size: 10px; font-weight: 600; "
                    f"letter-spacing: 0.5px; border: none;")
    lay.addWidget(t)

    v = QLabel(value)
    v.setStyleSheet(f"color: {color}; font-size: {value_px}px; font-weight: 800; "
                    f"font-family: Consolas; border: none;")
    v.setWordWrap(True)
    lay.addWidget(v)

    if subtitle:
        s = QLabel(subtitle)
        s.setStyleSheet(f"color: {C_DIM}; font-size: 9px; border: none;")
        s.setWordWrap(True)
        lay.addWidget(s)

    lay.addStretch()
    return card


def _cards_row(*cards, spacing: int = 10) -> QWidget:
    w = QWidget()
    h = QHBoxLayout(w)
    h.setSpacing(spacing)
    h.setContentsMargins(0, 0, 0, 0)
    for c in cards:
        h.addWidget(c)
    return w


def _table(rows: int, cols: int, headers: list[str],
           max_height: int = 150, font: QFont = MONO) -> QTableWidget:
    t = QTableWidget(rows, cols)
    t.setHorizontalHeaderLabels(headers)
    t.horizontalHeader().setStretchLastSection(True)
    t.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft)
    t.verticalHeader().setVisible(False)
    t.setAlternatingRowColors(True)
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    t.setFont(font)
    t.setMaximumHeight(max_height)
    t.setShowGrid(True)
    return t


def _item(text: str, color: str | None = None, align=Qt.AlignmentFlag.AlignLeft) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    it.setTextAlignment(align | Qt.AlignmentFlag.AlignVCenter)
    if color:
        it.setForeground(QColor(color))
    return it


class ChartWidget(QWidget):
    def __init__(self, figsize=(6.5, 3.6), parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.figure = Figure(figsize=figsize, facecolor=C_BG)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.setStyleSheet(f"""
            QToolBar {{ background: {C_BG}; border: none; spacing: 2px; padding: 2px 4px; }}
            QToolButton {{
                color: {C_MUTED}; background: #262B36;
                border: none; border-radius: 4px;
                padding: 3px 8px; margin: 1px;
            }}
            QToolButton:hover   {{ background: #363E50; color: {C_TEXT}; }}
            QToolButton:checked {{ background: {C_ACCENT}; color: white; }}
        """)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas)

    def ax(self, *args, **kwargs):
        return self.figure.add_subplot(*args, **kwargs)

    def draw(self):
        self.canvas.draw()


# ── Main window ──────────────────────────────────────────────────────────────

class OptionsApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Options Quant Toolkit  v0.1.0")
        self.setMinimumSize(1400, 900)
        self.setStyleSheet(STYLES)

        self.ticker = "AAPL"
        self.market_df = None
        self.option_chain = None

        self._build_menu()
        self._build_ui()
        self._log("Options Quant Toolkit ready.", "OK")
        self.compute()

    # ── Logging ─────────────────────────────────────────────────────────────

    def _log(self, msg: str, level: str = "INFO") -> None:
        self.log_widget.push(msg, level)

    # ── Menu ────────────────────────────────────────────────────────────────

    def _build_menu(self):
        mb = self.menuBar()
        for name, items in [
            ("&File",  [("Exit", self.close)]),
            ("&Tools", [("Recompute", self.compute)]),
            ("&Data",  [("Fetch market data", self._fetch)]),
            ("&Help",  [("About", self._about)]),
        ]:
            m = mb.addMenu(name)
            for label, fn in items:
                a = QAction(label, self)
                a.triggered.connect(fn)
                m.addAction(a)

    def _about(self):
        QMessageBox.about(self, "About",
            "Options Quant Toolkit  v0.1.0\n\n"
            "Pricing · Greeks · Vol Surface · Risk · Hedging\n"
            "Hull (10th ed.) · Hilpisch · Gatheral · Hagan")

    # ── UI skeleton ─────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        root_lay = QHBoxLayout(root)
        root_lay.setContentsMargins(10, 6, 10, 6)
        root_lay.setSpacing(10)

        # ── Left panel ──────────────────────────────────────────────────────
        left = self._build_left_panel()

        # ── Right tabs ──────────────────────────────────────────────────────
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()

        self.tab_contents: dict[str, QVBoxLayout] = {}
        for name in ("Pricer", "Greeks", "Vol Surface", "Risk", "Hedging", "Market"):
            inner = QWidget()
            lay = QVBoxLayout(inner)
            lay.setSpacing(10)
            lay.setContentsMargins(12, 10, 12, 10)
            scroll = QScrollArea()
            scroll.setWidget(inner)
            scroll.setWidgetResizable(True)
            self.tabs.addTab(scroll, name)
            self.tab_contents[name] = lay

        rl.addWidget(self.tabs)

        sp = QSplitter(Qt.Orientation.Horizontal)
        sp.addWidget(left)
        sp.addWidget(right)
        sp.setSizes([300, 1100])
        root_lay.addWidget(sp)

        self.sb = QStatusBar()
        self.setStatusBar(self.sb)
        self.sb.showMessage("Ready")

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        panel.setFixedWidth(300)
        lay = QVBoxLayout(panel)
        lay.setSpacing(8)
        lay.setContentsMargins(0, 4, 0, 4)

        # Ticker
        tg = QGroupBox("Symbol")
        tl = QHBoxLayout(tg)
        tl.setContentsMargins(10, 6, 10, 10)
        self.ticker_input = QLineEdit("AAPL")
        self.ticker_input.setPlaceholderText("e.g. SPY, TSLA")
        self.ticker_input.returnPressed.connect(self._fetch)
        fetch_btn = QPushButton("Fetch")
        fetch_btn.setFixedWidth(70)
        fetch_btn.clicked.connect(self._fetch)
        tl.addWidget(self.ticker_input)
        tl.addWidget(fetch_btn)
        lay.addWidget(tg)

        # Params
        pg = QGroupBox("Parameters")
        pf = QFormLayout(pg)
        pf.setSpacing(6)
        pf.setContentsMargins(12, 8, 12, 12)
        pf.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)

        def spin(lo, hi, val, dec=2, step=1.0, suffix=""):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setValue(val)
            s.setDecimals(dec)
            s.setSingleStep(step)
            if suffix:
                s.setSuffix(suffix)
            return s

        self.sS = spin(0.01, 1e6, 100, 2, 1.0, " $")
        self.sK = spin(0.01, 1e6, 100, 2, 1.0, " $")
        self.sT = spin(0.01, 50,  1.0, 3, 0.1, " y")
        self.sr = spin(0, 1,    0.05, 4, 0.01, "")
        self.ss = spin(0.001, 5, 0.20, 4, 0.01, "")
        self.sq = spin(0, 1,    0.0,  4, 0.01, "")

        for widget, label in [
            (self.sS, "Spot  S"),
            (self.sK, "Strike  K"),
            (self.sT, "Expiry  T"),
            (self.sr, "Rate  r"),
            (self.ss, "Vol  σ"),
            (self.sq, "Div  q"),
        ]:
            lbl = QLabel(label)
            lbl.setStyleSheet(f"color: {C_MUTED}; font-size: 12px; font-weight: 600;")
            pf.addRow(lbl, widget)

        lay.addWidget(pg)

        # Compute button
        btn = QPushButton("⟳  Compute")
        btn.setFixedHeight(42)
        btn.clicked.connect(self.compute)
        lay.addWidget(btn)

        # Quick-info box
        self.info_box = QLabel("ATM · S=K=100 · T=1y · σ=20%")
        self.info_box.setStyleSheet(
            f"background: #1E2330; color: {C_DIM}; font-size: 10px; "
            f"padding: 6px 10px; border-radius: 5px; border: 1px solid {C_BORDER};"
        )
        self.info_box.setWordWrap(True)
        lay.addWidget(self.info_box)

        # Activity log ──────────────────────────────────────────────────────
        log_label = QLabel("Activity Log")
        log_label.setStyleSheet(
            f"color: {C_DIM}; font-size: 9px; font-weight: 700; "
            f"letter-spacing: 0.5px; padding: 2px 0 0 0;"
        )
        lay.addWidget(log_label)

        self.log_widget = LogWidget()
        lay.addWidget(self.log_widget)   # expands to fill remaining vertical space

        return panel

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _params(self):
        return (self.sS.value(), self.sK.value(), self.sT.value(),
                self.sr.value(), self.ss.value(), self.sq.value())

    def _clear(self, name: str):
        lay = self.tab_contents[name]
        while lay.count():
            item = lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _add(self, tab: str, widget: QWidget):
        self.tab_contents[tab].addWidget(widget)

    def _chart(self, figsize=(6.5, 3.6)) -> ChartWidget:
        return ChartWidget(figsize=figsize)

    # ── Compute ─────────────────────────────────────────────────────────────

    def compute(self):
        S, K, T, r, sigma, q = self._params()
        moneyness = "ATM" if abs(S - K) / K < 0.01 else ("ITM" if S > K else "OTM")
        self.info_box.setText(
            f"{moneyness}  ·  S={S:.0f}  K={K:.0f}  T={T:.2f}y\n"
            f"r={r:.2%}  σ={sigma:.2%}  q={q:.2%}"
        )

        self.log_widget.separator()
        self._log(f"▶  Compute  S={S:.1f}  K={K:.1f}  T={T:.2f}y  σ={sigma:.1%}", "COMPUTE")

        for name in ("Pricer", "Greeks", "Vol Surface", "Risk", "Hedging"):
            self._clear(name)
        try:
            self._tab_pricer(S, K, T, r, sigma, q)
            self._tab_greeks(S, K, T, r, sigma, q)
            self._tab_vol(S, r)
            self._tab_risk()
            self._tab_hedging(S, K, T, r, sigma, q)
            self._market()
            self._log("✓  All models computed.", "OK")
            self.sb.showMessage("Computed", 3000)
        except Exception as exc:
            self._log(f"✗  {exc}", "ERROR")
            self.sb.showMessage(f"Error: {exc}", 8000)

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 1 — PRICER
    # ═══════════════════════════════════════════════════════════════════════

    def _tab_pricer(self, S, K, T, r, sigma, q):
        self._log("BSM  closed-form pricing…", "COMPUTE")
        t0 = time.perf_counter()
        call = bsm_price(S, K, T, r, sigma, q, "call")
        put  = bsm_price(S, K, T, r, sigma, q, "put")
        self._log(f"  BSM call=${call:.4f}  put=${put:.4f}  ({(time.perf_counter()-t0)*1e3:.1f}ms)", "OK")

        self._log("Binomial CRR N=500…", "COMPUTE")
        t0 = time.perf_counter()
        bc = crr_binomial(S, K, T, r, sigma, 500, q, "call")
        bp = crr_binomial(S, K, T, r, sigma, 500, q, "put")
        self._log(f"  Binomial call=${bc:.4f}  err={bc-call:+.5f}  ({(time.perf_counter()-t0)*1e3:.1f}ms)", "OK")

        self._log("Monte Carlo 50k paths (antithetic variates)…", "COMPUTE")
        t0 = time.perf_counter()
        mc, se = mc_european(S, K, T, r, sigma, 50_000, q, "call", seed=42)
        mp, _  = mc_european(S, K, T, r, sigma, 50_000, q, "put",  seed=42)
        self._log(f"  MC call=${mc:.4f} ±{se:.4f}  ({(time.perf_counter()-t0)*1e3:.0f}ms)", "OK")

        self._log("Carr-Madan FFT (N=4096)…", "COMPUTE")
        t0 = time.perf_counter()
        fc = carr_madan_price(S, K, T, r, sigma, q, "call")
        fp = carr_madan_price(S, K, T, r, sigma, q, "put")
        self._log(f"  FFT call=${fc:.4f}  err={fc-call:+.5f}  ({(time.perf_counter()-t0)*1e3:.1f}ms)", "OK")

        iv  = implied_vol(call, S, K, T, r, q, "call")
        pcp = abs(call - put - (S * np.exp(-q*T) - K * np.exp(-r*T))) < 1e-6
        self._log(f"  Impl. vol={iv:.3%}  PCP={'PASS' if pcp else 'FAIL'}", "INFO")

        # ── Metric cards ──────────────────────────────────────────────────
        row = _cards_row(
            _make_card("BSM CALL",       f"${call:.4f}", C_CALL,   f"K={K}  T={T:.2f}y  σ={sigma:.2%}"),
            _make_card("BSM PUT",        f"${put:.4f}",  C_PUT,    f"Put-call parity: {'✓ PASS' if pcp else '✗ FAIL'}"),
            _make_card("IMPLIED VOL",    f"{iv:.3%}" if iv else "N/A", C_ACCENT, "Backed out from BSM call"),
            _make_card("PUT-CALL PARITY", "✓  PASS" if pcp else "✗  FAIL",
                       C_CALL if pcp else C_PUT, f"C−P−(Se⁻qᵀ−Ke⁻rᵀ) < 1e−6"),
        )
        self._add("Pricer", row)

        # ── Methods table ─────────────────────────────────────────────────
        tg = QGroupBox("Pricing Methods — Call & Put Comparison")
        tl = QVBoxLayout(tg)
        tl.setContentsMargins(10, 8, 10, 10)

        t = _table(4, 5,
                   ["Method", "Call", "Put", "Δ Call vs BSM", "Note"],
                   max_height=160)
        rows = [
            ("Black-Scholes-Merton", call, put,  0,          "Closed-form benchmark"),
            ("CRR Binomial N=500",   bc,   bp,   bc-call,    "Converges to BSM"),
            (f"Monte Carlo 50K",     mc,   mp,   mc-call,    f"±{se:.4f} std error"),
            ("Carr-Madan FFT",       fc,   fp,   fc-call,    "Characteristic function"),
        ]
        for i, (method, c, p, err, note) in enumerate(rows):
            t.setItem(i, 0, _item(method))
            t.setItem(i, 1, _item(f"${c:.4f}", C_CALL))
            t.setItem(i, 2, _item(f"${p:.4f}", C_PUT))
            color = C_CALL if i == 0 else (C_DIM if abs(err) < 0.001 else C_WARN)
            t.setItem(i, 3, _item("—" if i == 0 else f"{err:+.5f}", color))
            t.setItem(i, 4, _item(note, C_DIM))

        t.resizeColumnsToContents()
        t.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        tl.addWidget(t)
        self._add("Pricer", tg)

        # ── Chart: price vs spot ───────────────────────────────────────────
        ch = self._chart((7, 3.8))
        ax = ch.ax(111)
        sr = np.linspace(S * 0.4, S * 1.6, 300)
        ax.plot(sr, [bsm_price(s, K, T, r, sigma, q, "call") for s in sr],
                color=C_CALL, lw=2, label="Call")
        ax.plot(sr, [bsm_price(s, K, T, r, sigma, q, "put")  for s in sr],
                color=C_PUT,  lw=2, label="Put")
        ax.plot(sr, np.maximum(sr - K, 0), "--", color=C_ACCENT, alpha=0.4, lw=1.5, label="Intrinsic")
        ax.axvline(K, color=C_DIM, ls=":", lw=1, alpha=0.5)
        ax.plot(S, call, "o", color="white", ms=7, zorder=5)
        ax.set_xlabel("Spot Price ($)")
        ax.set_ylabel("Option Price ($)")
        ax.set_title("BSM Option Price vs Spot")
        ax.legend()
        ch.draw()
        self._add("Pricer", ch)

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 2 — GREEKS
    # ═══════════════════════════════════════════════════════════════════════

    def _tab_greeks(self, S, K, T, r, sigma, q):
        self._log("Analytical Greeks (shared d1/d2 kernel)…", "COMPUTE")
        gc = all_greeks(S, K, T, r, sigma, q, "call")
        gp = all_greeks(S, K, T, r, sigma, q, "put")
        self._log(
            f"  Δ={gc['delta']:+.4f}  Γ={gc['gamma']:.4f}  "
            f"Θ={gc['theta']/365:.4f}/d  ν={gc['vega']:.4f}",
            "OK",
        )

        GCOL = {"delta": C_CALL, "gamma": C_WARN, "theta": C_PUT,
                "vega": C_ACCENT, "rho": C_PURPLE}
        GLABEL = {"delta": "Delta  Δ", "gamma": "Gamma  Γ",
                  "theta": "Theta  Θ", "vega": "Vega  ν", "rho": "Rho  ρ"}
        GDEF  = {"delta": "∂V/∂S", "gamma": "∂²V/∂S²",
                 "theta": "∂V/∂t (ann.)", "vega": "∂V/∂σ", "rho": "∂V/∂r"}

        # ── Cards ─────────────────────────────────────────────────────────
        cards_w = QWidget()
        grid = QGridLayout(cards_w)
        grid.setSpacing(10)
        grid.setContentsMargins(0, 0, 0, 0)

        keys = list(GCOL.keys())
        for i, k in enumerate(keys):
            card = _make_card(
                GLABEL[k],
                f"Call: {gc[k]:+.4f}   Put: {gp[k]:+.4f}",
                GCOL[k],
                f"{GDEF[k]}  ·  {_greek_interp(k, gc[k])}",
                value_px=15,
            )
            card.setMinimumHeight(90)
            grid.addWidget(card, i // 3, i % 3)

        self._add("Greeks", cards_w)

        # ── Table ─────────────────────────────────────────────────────────
        tg = QGroupBox("Greeks — Detailed")
        tl = QVBoxLayout(tg)
        tl.setContentsMargins(10, 8, 10, 10)

        t = _table(5, 5, ["Greek", "Call", "Put", "C−P", "Formula"], max_height=170)
        for i, k in enumerate(keys):
            diff = gc[k] - gp[k]
            t.setItem(i, 0, _item(GLABEL[k], GCOL[k]))
            t.setItem(i, 1, _item(f"{gc[k]:+.6f}", C_CALL))
            t.setItem(i, 2, _item(f"{gp[k]:+.6f}", C_PUT))
            t.setItem(i, 3, _item(f"{diff:+.6f}"))
            t.setItem(i, 4, _item(GDEF[k], C_DIM))
        t.resizeColumnsToContents()
        t.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        tl.addWidget(t)
        self._add("Greeks", tg)

        # ── Charts ────────────────────────────────────────────────────────
        self._log("  Building Greeks vs Spot & Maturity charts…", "INFO")
        ch = self._chart((7.5, 3.8))
        ax1 = ch.figure.add_subplot(121)
        ax2 = ch.figure.add_subplot(122)

        sr = np.linspace(S * 0.4, S * 1.6, 200)
        tr = np.linspace(0.05, 2, 100)

        for k in keys:
            vals_s = [all_greeks(s, K, T, r, sigma, q, "call")[k] for s in sr]
            vals_t = [all_greeks(S, K, t, r, sigma, q, "call")[k] for t in tr]
            ax1.plot(sr, vals_s, color=GCOL[k], label=GLABEL[k], lw=1.8)
            ax2.plot(tr, vals_t, color=GCOL[k], label=GLABEL[k], lw=1.8)

        ax1.axvline(K, color=C_DIM, ls=":", lw=1, alpha=0.5)
        ax1.axvline(S, color="white", ls="--", lw=1, alpha=0.3)
        ax1.set_xlabel("Spot Price ($)")
        ax1.set_ylabel("Greek Value")
        ax1.set_title("Greeks vs Spot  (call)")

        ax2.set_xlabel("Time to Expiry (years)")
        ax2.set_ylabel("Greek Value")
        ax2.set_title("Greeks vs Maturity  (call)")
        ax2.legend(loc="upper right", framealpha=0.6)

        ch.draw()
        self._add("Greeks", ch)

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 3 — VOL SURFACE
    # ═══════════════════════════════════════════════════════════════════════

    def _tab_vol(self, S, r):
        self._log("Building vol surface (7 maturities × 31 strikes)…", "COMPUTE")
        strikes_pct = np.arange(0.70, 1.31, 0.02)
        maturities  = np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
        X, Y = np.meshgrid(strikes_pct * S, maturities)
        Z = np.clip(0.20 + 0.08 * (X / S - 1)**2 + 0.03 * np.log(Y + 0.5), 0.05, 0.8)

        atm_1y   = float(0.20 + 0.03 * np.log(1.5))
        term_prem = float((0.20 + 0.03 * np.log(2.5)) - (0.20 + 0.03 * np.log(0.6)))
        skew_pts  = 0.20 + 0.5 * np.log(np.array([0.85, 1.15]))**2 + 0.1 * np.log(np.array([0.85, 1.15]))
        skew_25d  = float((skew_pts[0] - skew_pts[1]) * 100)

        self._log(
            f"  ATM 1y={atm_1y:.1%}  25Δ skew={skew_25d:+.1f}vpts  "
            f"range=[{Z.min():.1%},{Z.max():.1%}]",
            "OK",
        )

        row = _cards_row(
            _make_card("ATM IV  (1y)",     f"{atm_1y:.1%}",           C_CALL,   "At-the-money 1-year implied vol"),
            _make_card("25Δ SKEW",          f"{skew_25d:+.1f} vpts",   C_WARN,   "OTM Put IV − OTM Call IV"),
            _make_card("TERM PREMIUM",      f"{term_prem:.1%}",         C_ACCENT, "2y ATM IV − 3m ATM IV"),
            _make_card("SURFACE RANGE",     f"{Z.min():.1%} – {Z.max():.1%}", C_PURPLE, "Min–max across all strikes & maturities"),
        )
        self._add("Vol Surface", row)

        # ── 3D surface ────────────────────────────────────────────────────
        ch3d = self._chart((8, 4.8))
        ch3d.figure.set_constrained_layout(False)
        ax3 = ch3d.figure.add_subplot(111, projection="3d")
        surf = ax3.plot_surface(X, Y, Z, cmap="viridis", alpha=0.92,
                                linewidth=0, antialiased=True)
        ch3d.figure.colorbar(surf, ax=ax3, shrink=0.55, aspect=20,
                             pad=0.12, label="Implied Vol")
        ax3.set_xlabel("Strike ($)", labelpad=8)
        ax3.set_ylabel("Maturity (y)", labelpad=8)
        ax3.set_zlabel("IV", labelpad=6)
        ax3.set_title("Implied Volatility Surface", pad=12)
        ax3.view_init(elev=28, azim=-55)
        ch3d.figure.subplots_adjust(left=0.02, right=0.82, bottom=0.06, top=0.96)
        ch3d.draw()
        self._add("Vol Surface", ch3d)

        # ── Term structure + smile ─────────────────────────────────────────
        ch2 = self._chart((7.5, 3.4))
        ax1 = ch2.figure.add_subplot(121)
        ax2 = ch2.figure.add_subplot(122)

        m   = np.linspace(0.1, 2, 40)
        atm = 0.20 + 0.03 * np.log(m + 0.5)
        ax1.plot(m, atm, color=C_ACCENT, lw=2.5, marker="o", ms=3)
        for mi, lab in [(0.25, "3m"), (1.0, "1y"), (2.0, "2y")]:
            idx = int(np.argmin(np.abs(m - mi)))
            ax1.annotate(f"{atm[idx]:.1%}", (m[idx], atm[idx]),
                         textcoords="offset points", xytext=(0, 10),
                         ha="center", fontsize=8, color=C_MUTED)
        ax1.set_xlabel("Maturity (years)")
        ax1.set_ylabel("ATM Implied Vol")
        ax1.set_title("Term Structure of ATM Vol")
        ax1.grid(True, alpha=0.3)

        ks     = np.linspace(S * 0.75, S * 1.25, 80)
        kk     = np.log(ks / S)
        smile  = np.clip(0.20 + 0.5 * kk**2 + 0.10 * kk, 0.05, 0.8)
        ax2.plot(ks / S, smile, color=C_WARN, lw=2.5)
        ax2.fill_between(ks / S, smile.min(), smile, alpha=0.08, color=C_WARN)
        for k_val, lab in [(0.85, "OTM Put"), (1.0, "ATM"), (1.15, "OTM Call")]:
            idx = int(np.argmin(np.abs(ks / S - k_val)))
            ax2.annotate(f"{smile[idx]:.1%}", (ks[idx] / S, smile[idx]),
                         textcoords="offset points", xytext=(0, 10),
                         ha="center", fontsize=8, color=C_MUTED)
        ax2.set_xlabel("Moneyness  K/S")
        ax2.set_ylabel("Implied Vol")
        ax2.set_title("Volatility Smile  (T = 1y)")
        ax2.grid(True, alpha=0.3)

        ch2.draw()
        self._add("Vol Surface", ch2)

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 4 — RISK
    # ═══════════════════════════════════════════════════════════════════════

    def _tab_risk(self):
        self._log("Risk metrics — VaR / ES (1 000 simulated returns)…", "RISK")
        rng = np.random.default_rng(42)
        ret = rng.normal(0.0005, 0.02, 1000)

        v95  = var_historical(ret, 0.95)
        v99  = var_historical(ret, 0.99)
        es95 = es_historical(ret, 0.95)
        vp   = var_parametric(ret, 0.95)
        self._log(f"  VaR95={v95:.4f}  VaR99={v99:.4f}  ES95={es95:.4f}  param={vp:.4f}", "OK")

        row = _cards_row(
            _make_card("VAR 95%",      f"{v95:.4f}", C_PUT,    "Historical — 1-day loss threshold"),
            _make_card("VAR 99%",      f"{v99:.4f}", "#FF8A65","Historical — stricter confidence"),
            _make_card("ES 95%  CVaR", f"{es95:.4f}", C_WARN,  "Mean loss beyond the VaR threshold"),
            _make_card("VAR 95%  Par.", f"{vp:.4f}",  C_ACCENT,"Parametric — Normal distribution"),
        )
        self._add("Risk", row)

        # ── Volatility models ──────────────────────────────────────────────
        self._log("EWMA λ=0.94 volatility…", "GARCH")
        ewma_v = ewma_vol(ret)
        self._log("GARCH(1,1) conditional volatility…", "GARCH")
        t0 = time.perf_counter()
        garch_v = garch11_vol(ret)
        ann = np.sqrt(252)
        self._log(
            f"  EWMA σ={ewma_v[-1]*ann:.2%}  GARCH σ={garch_v[-1]*ann:.2%}  "
            f"realised={ret.std()*ann:.2%}  ({(time.perf_counter()-t0)*1e3:.0f}ms)",
            "OK",
        )

        vol_row = _cards_row(
            _make_card("EWMA VOL (ann.)",    f"{ewma_v[-1]*ann:.2%}",  C_ACCENT, "λ = 0.94  (RiskMetrics)"),
            _make_card("GARCH(1,1) (ann.)",  f"{garch_v[-1]*ann:.2%}", C_WARN,   "MLE parameters"),
            _make_card("REALISED VOL (ann.)", f"{ret.std()*ann:.2%}",  C_CALL,   "Sample std × √252"),
        )
        self._add("Risk", vol_row)

        # ── Return distribution ────────────────────────────────────────────
        ch = self._chart((7, 3.6))
        ax = ch.ax(111)
        ax.hist(ret, bins=55, color=C_ACCENT, alpha=0.65, edgecolor="none", density=True)
        ax.axvline(-v95, color=C_PUT,  ls="--", lw=2, label=f"VaR 95%  ({-v95:.4f})")
        ax.axvline(-v99, color="#FF8A65", ls="--", lw=2, label=f"VaR 99%  ({-v99:.4f})")
        ax.axvline(-es95, color=C_WARN, ls=":",  lw=2, label=f"ES 95%   ({-es95:.4f})")
        ax.set_xlabel("Daily Return")
        ax.set_ylabel("Density")
        ax.set_title("Return Distribution  (1 000 simulated days, μ=0.05%, σ=2%)")
        ax.legend()
        ch.draw()
        self._add("Risk", ch)

        # ── Vol model chart ────────────────────────────────────────────────
        ch2 = self._chart((7, 3.2))
        ax2 = ch2.ax(111)
        ax2.fill_between(range(len(ewma_v)), 0, ewma_v,
                         alpha=0.1, color=C_ACCENT)
        ax2.plot(ewma_v,   color=C_ACCENT, lw=1.8, label="EWMA  λ=0.94")
        ax2.plot(garch_v,  color=C_WARN,   lw=1.8, label="GARCH(1,1)")
        ax2.scatter(range(len(ret)), np.abs(ret),
                    color=C_MUTED, s=1.5, alpha=0.25, label="|Returns|")
        ax2.set_xlabel("Period (days)")
        ax2.set_ylabel("Conditional Volatility")
        ax2.set_title("EWMA vs GARCH(1,1) — Conditional Volatility")
        ax2.legend()
        ch2.draw()
        self._add("Risk", ch2)

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 5 — HEDGING
    # ═══════════════════════════════════════════════════════════════════════

    def _tab_hedging(self, S, K, T, r, sigma, q):
        self._log("Delta hedge simulation — 5 000 paths, T=63d…", "COMPUTE")
        t0 = time.perf_counter()
        res = delta_hedge_simulation(
            S0=S, K=K, T=0.25, r=r, sigma=sigma, q=q,
            option_type="put", N_steps=63, N_sims=5000,
            rebalance_freq=1, transaction_cost=0.0, seed=42,
        )
        self._log(
            f"  premium=${res['option_price']:.4f}  "
            f"mean P&L=${res['pnl_mean']:.4f}  "
            f"σ=${res['hedging_error']:.4f}  "
            f"({(time.perf_counter()-t0)*1e3:.0f}ms)",
            "OK",
        )

        row = _cards_row(
            _make_card("OPTION PREMIUM", f"${res['option_price']:.4f}", C_CALL,   "Collected at inception"),
            _make_card("MEAN P&L",       f"${res['pnl_mean']:.4f}",    C_ACCENT, "Expected net outcome"),
            _make_card("HEDGING ERROR",  f"${res['hedging_error']:.4f}",C_WARN,   "Std dev of terminal P&L"),
            _make_card("5th–95th pct.",
                       f"${res['pnl_5pct']:.2f}  /  ${res['pnl_95pct']:.2f}",
                       C_PURPLE, "Worst/best 90% of outcomes", value_px=14),
        )
        self._add("Hedging", row)

        # ── P&L histogram ─────────────────────────────────────────────────
        ch = self._chart((7, 3.6))
        ax = ch.ax(111)
        ax.hist(res["final_pnl"], bins=60, color=C_ACCENT, alpha=0.7, edgecolor="none", density=True)
        ax.axvline(0, color="white", ls="-", lw=1, alpha=0.2)
        ax.axvline(res["pnl_mean"], color=C_CALL, ls="--", lw=2,
                   label=f"Mean  ${res['pnl_mean']:.4f}")
        ax.set_xlabel("Terminal P&L  ($)")
        ax.set_ylabel("Density")
        ax.set_title("Delta-Hedged Short Put — P&L Distribution  (5 000 paths, T=63d)")
        ax.legend()
        ch.draw()
        self._add("Hedging", ch)

        # ── Rebalance frequency study ──────────────────────────────────────
        self._log("Rebalance frequency study (5 configs × 2 000 paths)…", "COMPUTE")
        ch2 = self._chart((7, 3.4))
        ax2 = ch2.ax(111)
        freqs  = [1, 2, 5, 10, 21]
        errors = []
        for f in freqs:
            r2 = delta_hedge_simulation(
                S0=S, K=K, T=0.25, r=r, sigma=sigma, q=q,
                option_type="put", N_steps=63, N_sims=2000,
                rebalance_freq=f, transaction_cost=0.0, seed=42,
            )
            errors.append(r2["hedging_error"])
        self._log(f"  errors={[f'${e:.2f}' for e in errors]}", "OK")

        colors = [C_CALL, C_ACCENT, C_WARN, "#FF8A65", C_PUT]
        bars = ax2.bar([f"Every\n{f}d" for f in freqs], errors, color=colors,
                       width=0.55, edgecolor="none")
        for bar, e in zip(bars, errors):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f"${e:.2f}", ha="center", va="bottom", fontsize=9, color=C_TEXT)
        ax2.set_xlabel("Rebalance Frequency")
        ax2.set_ylabel("Hedging Error  ($  std dev)")
        ax2.set_title("Rebalance Frequency vs Hedging Error  (more frequent = lower error)")
        ax2.set_ylim(0, max(errors) * 1.25)
        ch2.draw()
        self._add("Hedging", ch2)

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 6 — MARKET
    # ═══════════════════════════════════════════════════════════════════════

    def _fetch(self):
        ticker = self.ticker_input.text().strip().upper() or "AAPL"
        self.ticker = ticker
        self.log_widget.separator()
        self._log(f"→  Fetching {ticker} from Yahoo Finance…", "FETCH")
        self.sb.showMessage(f"Fetching {ticker} …")
        try:
            t0 = time.perf_counter()
            df = get_spot_history(ticker, period="1mo")
            self.market_df = df if df is not None and not df.empty else None
            if self.market_df is not None:
                last_close = float(df["Close"].iloc[-1])
                self._log(
                    f"  ← Price history: {len(df)} sessions, "
                    f"last close ${last_close:.2f}  "
                    f"({(time.perf_counter()-t0)*1e3:.0f}ms)",
                    "OK",
                )
                self.sS.setValue(last_close)

            self._log(f"→  Fetching option chain for {ticker}…", "FETCH")
            t1 = time.perf_counter()
            chain = get_option_chain(ticker)
            self.option_chain = chain
            n_exp = len(chain.get("expirations", []))
            nearest = chain.get("expiration", "N/A")
            n_calls = len(chain.get("calls", []))
            n_puts  = len(chain.get("puts", []))
            self._log(
                f"  ← Chain: {n_exp} expirations, nearest={nearest}, "
                f"{n_calls} calls / {n_puts} puts  "
                f"({(time.perf_counter()-t1)*1e3:.0f}ms)",
                "OK",
            )

            if chain and "impliedVolatility" in chain["calls"].columns:
                iv = chain["calls"]["impliedVolatility"].dropna().mean()
                if iv > 0:
                    self._log(f"  ← Avg call IV: {float(iv):.1%}", "INFO")
                    self.ss.setValue(float(iv))

            self.sb.showMessage(f"{ticker} fetched — recomputing …", 5000)
        except Exception as e:
            self._log(f"✗  Fetch error: {str(e)[:120]}", "ERROR")
            self.sb.showMessage(f"Fetch error: {str(e)[:100]}", 8000)
        self.compute()

    def _market(self):
        self._clear("Market")
        df    = self.market_df
        chain = self.option_chain

        if df is None or chain is None:
            placeholder = QLabel(
                "No market data loaded.\n\nEnter a ticker in the left panel and click  Fetch.",
            )
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            placeholder.setStyleSheet(
                f"color: {C_DIM}; font-size: 14px; padding: 60px;"
            )
            self._add("Market", placeholder)
            return

        S   = float(df["Close"].iloc[-1])
        ret = df["Close"].pct_change().dropna()
        vol = float(ret.std() * np.sqrt(252))
        avg_iv = chain["calls"]["impliedVolatility"].dropna().mean() \
                 if "impliedVolatility" in chain["calls"].columns else 0

        row = _cards_row(
            _make_card("CURRENT PRICE",  f"${S:.2f}",          C_CALL,   f"Last close · {self.ticker}"),
            _make_card("REALISED VOL",   f"{vol:.2%}",          C_ACCENT, f"Annualised · {len(df)} trading days"),
            _make_card("AVG IV  (calls)", f"{float(avg_iv):.2%}" if avg_iv else "N/A",
                       C_WARN, "Nearest expiry option chain"),
            _make_card("EXPIRATIONS",    str(len(chain["expirations"])),
                       C_PURPLE, f"Nearest: {chain.get('expiration', 'N/A')}"),
        )
        self._add("Market", row)

        # ── Price chart ───────────────────────────────────────────────────
        ch = self._chart((7, 3.4))
        ax = ch.ax(111)
        ax.plot(df.index, df["Close"], color=C_CALL, lw=1.8)
        ax.fill_between(df.index, df["Close"].min() * 0.99, df["Close"],
                        alpha=0.08, color=C_CALL)
        ax.set_xlabel("Date")
        ax.set_ylabel("Price  ($)")
        ax.set_title(f"{self.ticker}  —  1-Month Price History")
        ax.grid(True, alpha=0.25)
        ch.draw()
        self._add("Market", ch)

        # ── Option chain tables ───────────────────────────────────────────
        tg = QGroupBox(f"Option Chain  —  {chain.get('expiration', 'N/A')}")
        tl = QVBoxLayout(tg)
        tl.setContentsMargins(10, 8, 10, 10)
        tl.setSpacing(8)

        for label, color, df_side in [
            ("CALLS", C_CALL, chain["calls"]),
            ("PUTS",  C_PUT,  chain["puts"]),
        ]:
            header = _lbl(f"●  {label}", 11, color, bold=True)
            tl.addWidget(header)

            sub = df_side[["strike", "lastPrice", "bid", "ask",
                            "impliedVolatility", "volume", "openInterest"]].copy()
            sub = sub.sort_values("strike").head(12)

            t = _table(len(sub), 6,
                       ["Strike", "Last", "Bid", "Ask", "IV", "Vol / OI"],
                       max_height=180)
            for i, (_, row) in enumerate(sub.iterrows()):
                def safe(val, fmt):
                    return fmt.format(val) if pd.notna(val) else "—"
                t.setItem(i, 0, _item(f"{row['strike']:.1f}"))
                t.setItem(i, 1, _item(safe(row["lastPrice"], "${:.2f}"), color))
                t.setItem(i, 2, _item(safe(row["bid"], "${:.2f}")))
                t.setItem(i, 3, _item(safe(row["ask"], "${:.2f}")))
                t.setItem(i, 4, _item(safe(row["impliedVolatility"], "{:.1%}")))
                vol_oi = (
                    f"{int(row['volume'])}/{int(row['openInterest'])}"
                    if pd.notna(row["volume"]) and pd.notna(row["openInterest"])
                    else "—"
                )
                t.setItem(i, 5, _item(vol_oi, C_DIM))
            t.resizeColumnsToContents()
            t.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
            tl.addWidget(t)

        self._add("Market", tg)


# ── Utils ────────────────────────────────────────────────────────────────────

def _greek_interp(key: str, val: float) -> str:
    """One-liner interpretation of a Greek value."""
    if key == "delta":
        pct = abs(val) * 100
        return f"≈{pct:.0f}% probability proxy"
    if key == "gamma":
        return f"Δ moves {val:.4f} per $1 spot"
    if key == "theta":
        return f"${val/365:.4f}/day decay"
    if key == "vega":
        return f"${val/100:.4f} per 1 vol pt"
    if key == "rho":
        return f"${val/100:.4f} per 1% rate move"
    return ""


def main():
    app = QApplication(sys.argv)
    app.setPalette(DARK)
    w = OptionsApp()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

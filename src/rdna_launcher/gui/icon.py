"""Programmatic vector icon generator for RDNA-Boosts Launcher & System Tray."""
from __future__ import annotations

from typing import Literal

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)

IconStatus = Literal["idle", "starting", "running", "building", "error"]

_STATUS_COLORS: dict[str, str] = {
    "idle": "#64748B",
    "starting": "#F59E0B",
    "running": "#22C55E",
    "building": "#38BDF8",
    "error": "#EF4444",
}

_ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)


def _render_icon_pixmap(size: int, status: IconStatus = "idle") -> QPixmap:
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)

    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    s = float(size)
    pad = s * 0.08
    body = QRectF(pad, pad, s - pad * 2.0, s - pad * 2.0)
    radius = s * 0.22

    # Base rounded square chip background
    bg_grad = QLinearGradient(body.topLeft(), body.bottomRight())
    bg_grad.setColorAt(0.0, QColor("#1F2633"))
    bg_grad.setColorAt(1.0, QColor("#11151C"))
    p.setBrush(bg_grad)
    border_pen = QPen(QColor("#334155"), max(1.0, s * 0.03))
    p.setPen(border_pen)
    p.drawRoundedRect(body, radius, radius)

    # Subtle outer corner pins for larger sizes
    if size >= 24:
        pin_color = QColor("#475569")
        p.setPen(QPen(pin_color, max(1.0, s * 0.035), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for frac in (0.32, 0.50, 0.68):
            pos = s * frac
            p.drawLine(QPointF(pos, pad * 0.35), QPointF(pos, pad * 0.95))
            p.drawLine(QPointF(pos, s - pad * 0.95), QPointF(pos, s - pad * 0.35))
            p.drawLine(QPointF(pad * 0.35, pos), QPointF(pad * 0.95, pos))
            p.drawLine(QPointF(s - pad * 0.95, pos), QPointF(s - pad * 0.35, pos))

    # Diagonal geometric RDNA Ember ribbon / die mark
    accent_grad = QLinearGradient(QPointF(s * 0.22, s * 0.22), QPointF(s * 0.78, s * 0.78))
    accent_grad.setColorAt(0.0, QColor("#FF6B57"))
    accent_grad.setColorAt(0.55, QColor("#E5483B"))
    accent_grad.setColorAt(1.0, QColor("#B91C1C"))

    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(accent_grad)

    # Upper-right L-frame inspired by high-performance chip die
    die_outer = QPainterPath()
    die_outer.moveTo(s * 0.26, s * 0.27)
    die_outer.lineTo(s * 0.73, s * 0.27)
    die_outer.lineTo(s * 0.73, s * 0.74)
    die_outer.lineTo(s * 0.57, s * 0.58)
    die_outer.lineTo(s * 0.57, s * 0.43)
    die_outer.lineTo(s * 0.42, s * 0.43)
    die_outer.closeSubpath()
    p.drawPath(die_outer)

    # Lower-left telemetry spark triangle in cyan
    spark_grad = QLinearGradient(QPointF(s * 0.25, s * 0.75), QPointF(s * 0.54, s * 0.46))
    spark_grad.setColorAt(0.0, QColor("#0EA5E9"))
    spark_grad.setColorAt(1.0, QColor("#7DD3FC"))
    p.setBrush(spark_grad)

    core = QPainterPath()
    core.moveTo(s * 0.27, s * 0.49)
    core.lineTo(s * 0.50, s * 0.73)
    core.lineTo(s * 0.27, s * 0.73)
    core.closeSubpath()
    p.drawPath(core)

    # Crisp diagonal core pulse bar
    if size >= 24:
        p.setBrush(QColor("#F8FAFC"))
        pulse = QPainterPath()
        pulse.moveTo(s * 0.36, s * 0.46)
        pulse.lineTo(s * 0.43, s * 0.46)
        pulse.lineTo(s * 0.55, s * 0.64)
        pulse.lineTo(s * 0.48, s * 0.64)
        pulse.closeSubpath()
        p.drawPath(pulse)

    # Status dot badge for running / building / error tray states (always draw on idle? subtle ring)
    if status != "idle":
        dot_color = QColor(_STATUS_COLORS.get(status, "#64748B"))
        dot_d = max(5.0, s * 0.29)
        dot_x = s - dot_d - s * 0.03
        dot_y = s - dot_d - s * 0.03
        # Dark outer cutout ring for crisp separation
        p.setBrush(QColor("#0D1117"))
        p.setPen(Qt.PenStyle.NoPen)
        ring = max(1.0, s * 0.045)
        p.drawEllipse(QRectF(dot_x - ring, dot_y - ring, dot_d + ring * 2.0, dot_d + ring * 2.0))
        p.setBrush(dot_color)
        p.drawEllipse(QRectF(dot_x, dot_y, dot_d, dot_d))

    p.end()
    return pm


def create_app_icon(status: IconStatus = "idle") -> QIcon:
    """Create a multi-resolution QIcon emblem with optional tray status dot."""
    icon = QIcon()
    for size in _ICON_SIZES:
        icon.addPixmap(_render_icon_pixmap(size, status))
    return icon

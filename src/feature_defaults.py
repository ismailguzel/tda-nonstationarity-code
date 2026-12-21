"""BeTiSe 0.6.0 overlay defaults. Each scenario enables its own features."""

ALL_FEATURES_OFF = {
    "linear_trend": {"enabled": False},
    "quadratic_trend": {"enabled": False},
    "cubic_trend": {"enabled": False},
    "exponential_trend": {"enabled": False},
    "damped_trend": {"enabled": False},
    "arch": {"enabled": False},
    "garch": {"enabled": False},
    "egarch": {"enabled": False},
    "aparch": {"enabled": False},
    "mean_shift": {"enabled": False},
    "variance_shift": {"enabled": False},
    "trend_shift": {"enabled": False},
    "point_anomaly": {"enabled": False},
    "collective_anomaly": {"enabled": False},
    "contextual_anomaly": {"enabled": False},
}

"""Classical test statistics shared by ctests.py and transfer.py."""
import warnings
import numpy as np
from scipy import stats

warnings.filterwarnings("ignore")
N, ALPHA, P_AR, SEED = 500, 0.05, 5, 42
NW_LAGS = int(np.floor(4 * (N / 100) ** (2 / 9)))           # 5 for n = 500
TT = np.arange(N, dtype=float)
X0 = np.column_stack([np.ones(N), TT])
H0 = X0 @ np.linalg.solve(X0.T @ X0, X0.T)                  # projection on [1, t]
TAUS = np.arange(int(0.15 * N), int(0.85 * N) + 1)
W = np.maximum(TT[:, None] - TAUS[None, :], 0.0)            # kink regressors (t - tau)_+
U = W - H0 @ W                                              # residualised on [1, t]
UT = TT - TT.mean()


def lrv(S: np.ndarray) -> np.ndarray:
    """Newey-West long-run variance of each column (Bartlett kernel, NW_LAGS lags)."""
    S = S if S.ndim == 2 else S[:, None]
    n = len(S)
    v = (S * S).sum(0) / n
    for k in range(1, NW_LAGS + 1):
        v = v + 2 * (1 - k / (NW_LAGS + 1)) * (S[k:] * S[:-k]).sum(0) / n
    return np.maximum(v, 1e-12)


def ar_resid(z: np.ndarray, p: int = P_AR) -> np.ndarray:
    Y = z[p:]
    X = np.column_stack([np.ones(len(Y))] + [z[p - k:-k] for k in range(1, p + 1)])
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return Y - X @ b


def sup_lm_slope(z: np.ndarray) -> float:
    e0 = z - H0 @ z
    s = U * e0[:, None]
    return float(((s.sum(0) ** 2) / (N * lrv(s))).max())


def one(z: np.ndarray) -> dict:
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.stats.diagnostic import het_arch
    out = {}
    out["S_p"] = adfuller(z, regression="c", autolag="AIC")[1]
    out["S_ct_p"] = adfuller(z, regression="ct", autolag="AIC")[1]
    e = ar_resid(z)
    lm, lm_p = het_arch(e, nlags=5)[:2]
    out["V_stat"], out["V_p"] = lm, lm_p
    b = UT @ z / (UT @ UT)
    eT = z - H0 @ z
    wT = b ** 2 * (UT @ UT) ** 2 / (N * lrv(UT * eT)[0])
    out["T_stat"], out["T_p"] = wT, stats.chi2.sf(wT, 1)
    out["R_stat"] = sup_lm_slope(z)
    ed = z - z.mean()
    cm = np.abs(np.cumsum(ed)).max() / np.sqrt(N * lrv(ed)[0])
    out["M_stat"], out["M_p"] = cm, stats.kstwobign.sf(cm)
    x = e ** 2 - (e ** 2).mean()
    cq = np.abs(np.cumsum(x)).max() / np.sqrt(len(x) * lrv(x)[0])
    out["Q_stat"], out["Q_p"] = cq, stats.kstwobign.sf(cq)
    m = len(e)
    G = np.abs(e - e.mean()).max() / e.std(ddof=1)
    t2 = m * (m - 2) * G ** 2 / max((m - 1) ** 2 - m * G ** 2, 1e-12)
    out["P_stat"], out["P_p"] = G, min(1.0, 2 * m * stats.t.sf(np.sqrt(t2), m - 2))
    return out

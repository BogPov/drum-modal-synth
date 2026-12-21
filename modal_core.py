from __future__ import annotations

from functools import lru_cache
import math
from dataclasses import dataclass
import wave
import numpy as np



# параметры по умолчанию
DEFAULT_SR = 44100
DEFAULT_ALPHA = 0.75
DEFAULT_DURATION = 2.0

# пороги численной устойчивости
_EPS_VELOCITY = 1e-12
_EPS_OMEGA = 1e-8
_PEAK_TARGET = 0.95


@lru_cache(maxsize=1024)
def bessel_j(m: int, x: float, max_terms: int = 50) -> float:
    """J_m(x) через степенной ряд реккурентно"""
    if m < 0:
        sign = 1 if (m % 2 == 0) else -1
        return sign * bessel_j(-m, x, max_terms)
    if x == 0.0:
        return 1.0 if m == 0 else 0.0

    term = 1.0
    half = x * 0.5
    for i in range(1, m + 1):
        term *= half / i

    s = term
    x2_over_4 = half * half
    for k in range(1, max_terms):
        term *= -x2_over_4 / (k * (k + m))
        s += term
        if abs(term) < 1e-16 * (abs(s) + 1e-30):
            break
    return s


def bessel_j_prime(m: int, x: float, h: float = 1e-6) -> float:
    """численная производная J_m'(x)"""
    return (bessel_j(m, x + h) - bessel_j(m, x - h)) / (2.0 * h)


def bessel_j_vec(m: int, x_arr: np.ndarray) -> np.ndarray:
    """J_m для массива numpy (поэлементно)"""
    x_arr = np.asarray(x_arr, dtype=float)
    out = np.empty_like(x_arr)
    it = np.nditer(x_arr, flags=["multi_index"])
    for val in it:
        out[it.multi_index] = bessel_j(m, float(val))
    return out



def _bisect_root(m: int, a: float, b: float, ya: float, iters: int = 50) -> float:
    """бисекция на интервале [a, b]"""
    for _ in range(iters):
        mid = 0.5 * (a + b)
        ym = bessel_j(m, mid)
        if ya * ym <= 0.0:
            b = mid
        else:
            a = mid
            ya = ym
    return 0.5 * (a + b)


def _newton_refine(m: int, root: float, iters: int = 6) -> float:
    """уточнение корня методом ньютона"""
    for _ in range(iters):
        y = bessel_j(m, root)
        yp = bessel_j_prime(m, root)
        if abs(yp) < 1e-14:
            break
        root -= y / yp
    return root


def find_bessel_zeros(m: int, n_zeros: int, max_search: float = 100.0) -> list:
    """Первые n_zeros положительных корней J_m(x) = 0."""
    zeros = []
    x = max(0.1, m * 0.5)
    step = 0.25

    while len(zeros) < n_zeros and x < max_search:
        x1 = x
        y1 = bessel_j(m, x1)
        found = False

        for _ in range(400):
            x2 = x1 + step
            y2 = bessel_j(m, x2)
            if y1 * y2 < 0.0:
                root = _bisect_root(m, x1, x2, y1)
                root = _newton_refine(m, root)
                if root > 0.0 and (not zeros or root > zeros[-1] + 0.05):
                    zeros.append(root)
                x = root + 0.4
                found = True
                break
            x1, y1 = x2, y2

        if not found:
            x += 1.0

    return zeros


# кэш корней, чтобы не пересчитывать при повторных вызовах
_zeros_cache: dict[tuple[int, int], list[float]] = {}


def get_bessel_zeros(m: int, n_zeros: int) -> list:
    key = (m, n_zeros)
    if key not in _zeros_cache:
        _zeros_cache[key] = find_bessel_zeros(m, n_zeros)
    return _zeros_cache[key]




def project_initial_velocity(v0_func, m: int, k: float, a: float,
                             kind: str = "cos", n_r: int = 64, n_th: int = 48) -> float:
    """проекция поля начальной скорости v0 на моду (m, k)."""
    jmn = k * a
    j_next = bessel_j(m + 1, jmn)
    Nr = (a * a / 2.0) * (j_next * j_next)
    if Nr < 1e-30:
        return 0.0

    N_theta = 2.0 * math.pi if m == 0 else math.pi

    rs = np.linspace(0.0, a, n_r)
    ths = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    dr = rs[1] - rs[0]
    dth = ths[1] - ths[0]

    R, TH = np.meshgrid(rs, ths, indexing="ij")
    dA = R * dr * dth

    phi = bessel_j_vec(m, k * R)
    if m > 0:
        ang = np.cos(m * TH) if kind == "cos" else np.sin(m * TH)
        phi = phi * ang

    proj = np.sum(v0_func(R, TH) * phi * dA)
    return float(proj / (Nr * N_theta))


@dataclass
class Mode:
    omega_d: float
    gamma: float
    V0: float
    J_point: float
    Cn: float
    m: int
    kind: str
    k: float


def _make_impact_velocity(f_strength: float, sigma: float, impact_offset: float):
    """ гауссово поле начальной скорости удара со смещением по x """
    sigma2 = 2.0 * sigma * sigma

    def v0(R, TH):
        x = R * np.cos(TH)
        y = R * np.sin(TH)
        r_imp2 = (x - impact_offset) ** 2 + y ** 2
        return -f_strength * np.exp(-r_imp2 / sigma2)

    return v0


def _oscillator_velocity(V0: float, gamma: float, omega_d: float, t: np.ndarray) -> np.ndarray:
    if omega_d < _EPS_OMEGA:
        return np.zeros_like(t)
    env = np.exp(-gamma * t)
    return V0 * env * (np.cos(omega_d * t) - (gamma / omega_d) * np.sin(omega_d * t))


def compute_modes(
    gamma: float,
    T: float,
    rho: float,
    f_strength: float,
    radius: float = 0.2,
    max_m: int = 5,
    max_n: int = 4,
    sigma: float = 0.025,
    point_r: float = 0.0,
    point_theta: float = 0.0,
    impact_offset: float = 0.0,
) -> tuple[list[Mode], float]:

    c = math.sqrt(T / rho)
    v0_func = _make_impact_velocity(f_strength, sigma, impact_offset)
    modes: list[Mode] = []

    for m in range(max_m):
        zeros = get_bessel_zeros(m, max_n)
        for jmn in zeros:
            k = jmn / radius
            omega0 = c * k
            omega_d = math.sqrt(max(omega0 * omega0 - gamma * gamma, _EPS_OMEGA))

            V_A = project_initial_velocity(v0_func, m, k, radius, "cos")
            V_B = 0.0
            if impact_offset > 1e-6 and m > 0:
                V_B = project_initial_velocity(v0_func, m, k, radius, "sin")

            J_point = bessel_j(m, k * point_r)

            Cn = 0.0
            if m == 0:
                J1 = bessel_j(1, jmn)
                Cn = 2.0 * math.pi * (radius * radius) * J1 / jmn

            if abs(V_A) > _EPS_VELOCITY:
                modes.append(Mode(omega_d, gamma, V_A, J_point, Cn, m, "cos", k))
            if abs(V_B) > _EPS_VELOCITY:
                modes.append(Mode(omega_d, gamma, V_B, J_point, 0.0, m, "sin", k))

    return modes, c


def displacement_field(modes: list[Mode], radius: float, t: float,
                       n_r: int = 40, n_th: int = 60):
    """
    поле смещения u(r, θ) в момент t.
    возвращает X, Y, Z (метры) на сетке.
    """
    rs = np.linspace(0.0, radius, n_r)
    ths = np.linspace(0.0, 2.0 * math.pi, n_th)
    R, TH = np.meshgrid(rs, ths, indexing="ij")
    Z = np.zeros_like(R)

    for mode in modes:
        if mode.omega_d < _EPS_OMEGA:
            continue
        env = math.exp(-mode.gamma * t)
        q = (mode.V0 / mode.omega_d) * env * math.sin(mode.omega_d * t)
        if abs(q) < _EPS_VELOCITY:
            continue
        phi = bessel_j_vec(mode.m, mode.k * R)
        if mode.m == 0:
            ang = 1.0
        elif mode.kind == "cos":
            ang = np.cos(mode.m * TH)
        else:
            ang = np.sin(mode.m * TH)
        Z += q * phi * ang

    X = R * np.cos(TH)
    Y = R * np.sin(TH)
    return X, Y, Z


def _render_signal(modes: list[Mode], t: np.ndarray, alpha: float,
                   point_theta: float) -> np.ndarray:
    """ собирает итоговый сигнал из списка мод """
    n_samples = len(t)
    V_volume = np.zeros(n_samples)
    v_point = np.zeros(n_samples)

    for mode in modes:
        q_dot = _oscillator_velocity(mode.V0, mode.gamma, mode.omega_d, t)

        # вклад в скорость в точке
        if mode.m == 0:
            ang = 1.0
        elif mode.kind == "cos":
            ang = math.cos(mode.m * point_theta)
        else:
            ang = math.sin(mode.m * point_theta)
        v_point += mode.J_point * ang * q_dot

        # вклад в объёмную скорость (только m=0)
        if mode.m == 0 and mode.Cn != 0.0:
            V_volume += mode.Cn * q_dot

    return alpha * V_volume + (1.0 - alpha) * v_point


def _normalize_to_pcm(signal: np.ndarray) -> np.ndarray:
    """ нормализация по пику и конвертация в int16."""
    peak = np.max(np.abs(signal))
    if peak > 0.0:
        signal = signal / peak * _PEAK_TARGET
    signal = np.clip(signal, -1.0, 1.0)
    return np.int16(signal * 32767)


def synthesize(
    gamma: float,
    T: float,
    rho: float,
    f_strength: float,
    duration: float = DEFAULT_DURATION,
    sr: int = DEFAULT_SR,
    radius: float = 0.2,
    max_m: int = 5,
    max_n: int = 4,
    sigma: float = 0.025,
    alpha: float = DEFAULT_ALPHA,
    point_r: float = 0.0,
    point_theta: float = 0.0,
    impact_offset: float = 0.0,
) -> tuple[np.ndarray, int]:
    """
    возвращает (pcm_int16, sample_rate)
    """
    modes, _c = compute_modes(
        gamma=gamma,
        T=T,
        rho=rho,
        f_strength=f_strength,
        radius=radius,
        max_m=max_m,
        max_n=max_n,
        sigma=sigma,
        point_r=point_r,
        point_theta=point_theta,
        impact_offset=impact_offset,
    )

    n_samples = int(duration * sr)
    t = np.arange(n_samples) / sr

    signal = _render_signal(modes, t, alpha, point_theta)
    pcm = _normalize_to_pcm(signal)
    return pcm, sr


def write_wav(path: str, pcm: np.ndarray, sr: int) -> None:
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# первый корень J_0(x) = 0
J01 = 2.4048255577ы
F0_FACTOR = J01 / (2.0 * math.pi)

def f0_to_T(f0: float, a: float, rho: float):
    c = f0 * a / F0_FACTOR
    T = c * c * rho
    return T, c

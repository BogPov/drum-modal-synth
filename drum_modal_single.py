#!/usr/bin/env python3
"""
Модальный синтез звука удара по круглой мембране.

Всё реализовано самостоятельно:
- функция Бесселя J_m(x) — степенной ряд
- поиск корней J_m(x) = 0 — бисекция + Ньютон
- проекция начальной скорости удара на моды
- аналитическое решение затухающего осциллятора
- объёмная скорость + скорость в точке
- запись WAV через стандартный модуль wave

Без scipy. Зависимость: только numpy.
"""

import argparse
import math
from collections import namedtuple
import wave
import numpy as np


# ---------------------------------------------------------------------------
# Константы
# ---------------------------------------------------------------------------

# Первый корень J_0(x) = 0. Используется в формуле f01 ≈ 0.3827 * c / a
J01 = 2.4048255577
F0_FACTOR = J01 / (2.0 * math.pi)  # ≈ 0.3827

# Параметры по умолчанию
DEFAULT_SR = 44100
DEFAULT_ALPHA = 0.75
DEFAULT_DURATION = 2.0


# ---------------------------------------------------------------------------
# Функция Бесселя первого рода J_m(x)
# J_m(x) = sum_{k=0}^∞ (-1)^k / (k! (k+m)!) * (x/2)^{2k+m}
# Рекуррентное вычисление членов ряда (без явного факториала).
# ---------------------------------------------------------------------------

def bessel_j(m: int, x: float, max_terms: int = 50) -> float:
    """J_m(x) через степенной ряд. m — целое неотрицательное."""
    if m < 0:
        sign = 1 if (m % 2 == 0) else -1
        return sign * bessel_j(-m, x, max_terms)
    if x == 0.0:
        return 1.0 if m == 0 else 0.0

    # первый член k=0: (x/2)^m / m!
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
    """Численная производная J_m'(x)."""
    return (bessel_j(m, x + h) - bessel_j(m, x - h)) / (2.0 * h)


def bessel_j_vec(m: int, x_arr: np.ndarray) -> np.ndarray:
    """J_m для массива numpy (поэлементно)."""
    x_arr = np.asarray(x_arr, dtype=float)
    out = np.empty_like(x_arr)
    it = np.nditer(x_arr, flags=["multi_index"])
    for val in it:
        out[it.multi_index] = bessel_j(m, float(val))
    return out


# ---------------------------------------------------------------------------
# Поиск положительных корней J_m(x) = 0
# Начальные приближения из асимптотики: j_{m,n} ≈ π(n + m/2 - 1/4)
# Уточнение: бисекция, затем Ньютон.
# ---------------------------------------------------------------------------

def _bisect_root(m: int, a: float, b: float, ya: float, iters: int = 50) -> float:
    """Бисекция на интервале [a, b], где J_m меняет знак."""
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
    """Уточнение корня методом Ньютона."""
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
    # стартовая точка чуть правее 0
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


# Кэш корней, чтобы не пересчитывать при повторных вызовах
_zeros_cache = {}


def get_bessel_zeros(m: int, n_zeros: int) -> list:
    key = (m, n_zeros)
    if key not in _zeros_cache:
        _zeros_cache[key] = find_bessel_zeros(m, n_zeros)
    return _zeros_cache[key]


# ---------------------------------------------------------------------------
# Проекция начальной скорости на моду
# ˙A_mn(0) = ε_m / (π a² [J_{m+1}(j)]²) * ∬ v0 J_m(k r) {cos|sin}(mθ) r dr dθ
# ---------------------------------------------------------------------------

def project_initial_velocity(v0_func, m: int, k: float, a: float,
                             kind: str = "cos", n_r: int = 64, n_th: int = 48) -> float:
    """Проекция поля начальной скорости v0 на моду (m, k)."""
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


# ---------------------------------------------------------------------------
# Мода и синтез
# ---------------------------------------------------------------------------

Mode = namedtuple("Mode", "omega_d gamma V0 J_point Cn m kind")


def _make_impact_velocity(f_strength: float, sigma: float, impact_offset: float):
    """Гауссово поле начальной скорости удара (со смещением по x)."""
    sigma2 = 2.0 * sigma * sigma

    def v0(R, TH):
        x = R * np.cos(TH)
        y = R * np.sin(TH)
        r_imp2 = (x - impact_offset) ** 2 + y ** 2
        return f_strength * np.exp(-r_imp2 / sigma2)

    return v0


def _oscillator_velocity(V0: float, gamma: float, omega_d: float, t: np.ndarray) -> np.ndarray:
    """
    Скорость моды ˙q(t) при q(0)=0, ˙q(0)=V0.
    q(t) = (V0/ω_d) exp(-γt) sin(ω_d t)
    ˙q(t) = V0 exp(-γt) [cos(ω_d t) - (γ/ω_d) sin(ω_d t)]
    """
    if omega_d < 1e-8:
        return np.zeros_like(t)
    env = np.exp(-gamma * t)
    return V0 * env * (np.cos(omega_d * t) - (gamma / omega_d) * np.sin(omega_d * t))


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
):
    """
    Синтез сигнала удара по мембране.

    Возвращает (pcm_int16, sample_rate).
    """
    c = math.sqrt(T / rho)
    v0_func = _make_impact_velocity(f_strength, sigma, impact_offset)

    n_samples = int(duration * sr)
    t = np.arange(n_samples) / sr

    modes = []

    for m in range(max_m):
        zeros = get_bessel_zeros(m, max_n)
        for jmn in zeros:
            k = jmn / radius
            omega0 = c * k
            omega_d = math.sqrt(max(omega0 * omega0 - gamma * gamma, 1e-8))

            V_A = project_initial_velocity(v0_func, m, k, radius, "cos")
            V_B = 0.0
            if impact_offset > 1e-6 and m > 0:
                V_B = project_initial_velocity(v0_func, m, k, radius, "sin")

            J_point = bessel_j(m, k * point_r)

            Cn = 0.0
            if m == 0:
                J1 = bessel_j(1, jmn)
                Cn = 2.0 * math.pi * (radius * radius) * J1 / jmn

            if abs(V_A) > 1e-12:
                modes.append(Mode(omega_d, gamma, V_A, J_point, Cn, m, "cos"))
            if abs(V_B) > 1e-12:
                modes.append(Mode(omega_d, gamma, V_B, J_point, 0.0, m, "sin"))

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

    signal = alpha * V_volume + (1.0 - alpha) * v_point

    peak = np.max(np.abs(signal))
    if peak > 0.0:
        signal = signal / peak * 0.95
    signal = np.clip(signal, -1.0, 1.0)
    pcm = np.int16(signal * 32767)
    return pcm, sr


def write_wav(path: str, pcm: np.ndarray, sr: int) -> None:
    """Запись моно 16-бит WAV."""
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def f0_to_T(f0: float, a: float, rho: float):
    """Натяжение T из целевой основной частоты f01."""
    c = f0 * a / F0_FACTOR
    T = c * c * rho
    return T, c


# ---------------------------------------------------------------------------
# Предустановленные барабаны
# (name, radius, f0, rho, gamma, sigma, f_strength, max_m, max_n, impact_offset)
# ---------------------------------------------------------------------------

DrumPreset = namedtuple(
    "DrumPreset",
    "name radius f0 rho gamma sigma f_strength max_m max_n impact_offset"
)

DRUMS = [
    DrumPreset("test_snare_14",      0.178, 220, 0.26, 32.0, 0.016, 4.5, 5, 4, 0.0),
    DrumPreset("test_tom_12",        0.152, 160, 0.24, 14.0, 0.018, 3.8, 5, 4, 0.0),
    DrumPreset("test_kick_20",       0.254,  48, 0.28,  6.5, 0.035, 5.5, 4, 4, 0.0),
    DrumPreset("test_floor_16",      0.203,  85, 0.25,  9.0, 0.022, 4.2, 5, 4, 0.0),
    DrumPreset("test_tom_10_bright", 0.127, 210, 0.22, 16.0, 0.014, 3.5, 5, 4, 0.012),
]


def generate_five() -> None:
    """Сгенерировать 5 тестовых барабанов в текущую директорию."""
    print("Генерация 5 тестовых барабанов\n")
    print(f"{'Имя':<22} {'f0':>6} {'a':>7} {'ρ':>6} {'T':>8} {'c':>7} {'γ':>6}")
    print("-" * 70)

    for d in DRUMS:
        T, c = f0_to_T(d.f0, d.radius, d.rho)
        print(f"{d.name:<22} {d.f0:6.0f} {d.radius:7.3f} {d.rho:6.2f} "
              f"{T:8.0f} {c:7.1f} {d.gamma:6.1f}")

        pcm, sr = synthesize(
            gamma=d.gamma,
            T=T,
            rho=d.rho,
            f_strength=d.f_strength,
            duration=DEFAULT_DURATION,
            sr=DEFAULT_SR,
            radius=d.radius,
            max_m=d.max_m,
            max_n=d.max_n,
            sigma=d.sigma,
            alpha=0.72,
            point_r=d.radius * 0.35,
            point_theta=0.0,
            impact_offset=d.impact_offset,
        )
        out = f"{d.name}.wav"
        write_wav(out, pcm, sr)
        print(f"  → {out}")

    print("\nГотово.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Модальный синтез удара по круглой мембране (без scipy)"
    )
    parser.add_argument("--generate5", action="store_true",
                        help="Сгенерировать 5 тестовых барабанов")
    parser.add_argument("--gamma", type=float, help="γ, 1/с")
    parser.add_argument("--T", type=float, help="Натяжение T, Н/м")
    parser.add_argument("--rho", type=float, help="Плотность ρ, кг/м²")
    parser.add_argument("--f", type=float, help="Амплитуда начальной скорости удара")
    parser.add_argument("--radius", type=float, default=0.2, help="Радиус a, м")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION, help="Длительность, с")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Вес объёмной скорости α")
    parser.add_argument("--sigma", type=float, default=0.025, help="Ширина удара, м")
    parser.add_argument("--modes_m", type=int, default=5, help="Макс. порядок m")
    parser.add_argument("--modes_n", type=int, default=4, help="Число радиальных мод n")
    parser.add_argument("-o", "--output", type=str, default="drum.wav", help="Выходной WAV")
    args = parser.parse_args()

    if args.generate5:
        generate_five()
        return

    if None in (args.gamma, args.T, args.rho, args.f):
        parser.error("нужны --gamma --T --rho --f (или --generate5)")

    c = math.sqrt(args.T / args.rho)
    print(f"c = {c:.2f} м/с")
    print(f"f01 ≈ {c * F0_FACTOR / args.radius:.1f} Гц")

    pcm, sr = synthesize(
        gamma=args.gamma,
        T=args.T,
        rho=args.rho,
        f_strength=args.f,
        duration=args.duration,
        sr=DEFAULT_SR,
        radius=args.radius,
        max_m=args.modes_m,
        max_n=args.modes_n,
        sigma=args.sigma,
        alpha=args.alpha,
    )
    write_wav(args.output, pcm, sr)
    print(f"Сохранено: {args.output}  ({sr} Hz, 16-bit, {len(pcm)/sr:.2f} с)")


if __name__ == "__main__":
    main()

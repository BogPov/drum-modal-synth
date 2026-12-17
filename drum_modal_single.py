#!/usr/bin/env python3
"""
Модальный синтез звука удара по круглой мембране.
Всё реализовано самостоятельно: функции Бесселя, поиск корней,
проекции, осцилляторы, запись WAV. Без scipy.
"""

import argparse
import math
import struct
import wave
import numpy as np


# ---------------------------------------------------------------------------
# Функции Бесселя первого рода J_m(x) — ряд Тейлора
# J_m(x) = sum_{k=0}^∞ (-1)^k / (k! (k+m)!) * (x/2)^{2k+m}
# ---------------------------------------------------------------------------

def factorial(n):
    if n < 0:
        raise ValueError("factorial of negative")
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


def bessel_j(m, x, max_terms=40):
    """J_m(x) через степенной ряд. m — целое неотрицательное."""
    if m < 0:
        return (1 if m % 2 == 0 else -1) * bessel_j(-m, x, max_terms)
    if x == 0.0:
        return 1.0 if m == 0 else 0.0

    x2 = x * x / 4.0
    # первый член k=0
    term = 1.0
    for i in range(1, m + 1):
        term *= (x / 2.0) / i
    s = term
    k = 1
    while k < max_terms:
        term *= -x2 / (k * (k + m))
        s += term
        if abs(term) < 1e-16 * (abs(s) + 1e-30):
            break
        k += 1
    return s


def bessel_j_vec(m, x_arr, max_terms=40):
    """Векторизованная версия J_m для массива numpy."""
    x_arr = np.asarray(x_arr, dtype=float)
    out = np.empty_like(x_arr)
    it = np.nditer(x_arr, flags=["multi_index"])
    for x in it:
        out[it.multi_index] = bessel_j(m, float(x), max_terms)
    return out


# ---------------------------------------------------------------------------
# Поиск положительных корней J_m(x) = 0
# Используем известные асимптотические оценки как начальные приближения
# и уточняем методом Ньютона / бисекции.
# ---------------------------------------------------------------------------

def bessel_j_prime(m, x, h=1e-6):
    """Численная производная J_m'(x)."""
    return (bessel_j(m, x + h) - bessel_j(m, x - h)) / (2 * h)


def find_bessel_zeros(m, n_zeros, max_search=200.0):
    """
    Находит первые n_zeros положительных корней J_m(x) = 0.
    Начальные приближения — из асимптотики: j_{m,n} ≈ π(n + m/2 - 1/4)
    """
    zeros = []
    # стартовая точка чуть правее 0
    x = max(0.1, m * 0.5)
    while len(zeros) < n_zeros and x < max_search:
        # ищем смену знака
        step = 0.2
        x1 = x
        y1 = bessel_j(m, x1)
        found = False
        for _ in range(500):
            x2 = x1 + step
            y2 = bessel_j(m, x2)
            if y1 * y2 < 0:
                # бисекция
                a, b = x1, x2
                for _ in range(60):
                    mid = 0.5 * (a + b)
                    ym = bessel_j(m, mid)
                    if y1 * ym <= 0:
                        b = mid
                        y2 = ym
                    else:
                        a = mid
                        y1 = ym
                root = 0.5 * (a + b)
                # уточнение Ньютоном
                for _ in range(8):
                    y = bessel_j(m, root)
                    yp = bessel_j_prime(m, root)
                    if abs(yp) < 1e-14:
                        break
                    root -= y / yp
                if root > 0 and (not zeros or root > zeros[-1] + 0.01):
                    zeros.append(root)
                x = root + 0.3
                found = True
                break
            x1, y1 = x2, y2
        if not found:
            x += 1.0
    return zeros


# ---------------------------------------------------------------------------
# Проекция начальной скорости на моду
# ˙A_mn(0) = ε_m / (π a² [J_{m+1}(j)]²) * ∬ v0 J_m(k r) cos/sin(mθ) r dr dθ
# ---------------------------------------------------------------------------

def project_initial_velocity(v0_func, m, k, a, kind="cos", n_r=80, n_th=64):
    jmn = k * a
    j_next = bessel_j(m + 1, jmn)
    Nr = (a * a / 2.0) * (j_next * j_next)
    N_theta = 2.0 * math.pi if m == 0 else math.pi

    rs = np.linspace(0, a, n_r)
    ths = np.linspace(0, 2 * math.pi, n_th, endpoint=False)
    dr = rs[1] - rs[0]
    dth = ths[1] - ths[0]

    R, TH = np.meshgrid(rs, ths, indexing="ij")
    dA = R * dr * dth

    phi = bessel_j_vec(m, k * R)
    if m > 0:
        ang = np.cos(m * TH) if kind == "cos" else np.sin(m * TH)
        phi = phi * ang

    v0 = v0_func(R, TH)
    proj = np.sum(v0 * phi * dA)

    if Nr < 1e-30:
        return 0.0
    return float(proj / (Nr * N_theta))


# ---------------------------------------------------------------------------
# Синтез
# ---------------------------------------------------------------------------

def synthesize(
    gamma,
    T,
    rho,
    f_strength,
    duration=2.0,
    sr=44100,
    radius=0.2,
    max_m=5,
    max_n=4,
    sigma=0.025,
    alpha=0.75,
    point_r=0.0,
    point_theta=0.0,
    impact_offset=0.0,
):
    c = math.sqrt(T / rho)

    # корни Бесселя
    zeros = {}
    for m in range(max_m):
        zeros[m] = find_bessel_zeros(m, max_n)

    def v0_func(R, TH):
        x = R * np.cos(TH)
        y = R * np.sin(TH)
        r_imp = np.sqrt((x - impact_offset) ** 2 + y ** 2)
        return f_strength * np.exp(-(r_imp ** 2) / (2 * sigma * sigma))

    n_samples = int(duration * sr)
    t = np.arange(n_samples) / sr

    modes_A = []
    modes_B = []

    for m in range(max_m):
        for jmn in zeros[m]:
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

            if abs(V_A) > 1e-12 or abs(V_B) > 1e-12:
                modes_A.append((omega_d, gamma, V_A, J_point, Cn, m))
                if abs(V_B) > 1e-12:
                    modes_B.append((omega_d, gamma, V_B, J_point, m))

    V_volume = np.zeros(n_samples)
    v_point = np.zeros(n_samples)

    for omega_d, g, V0, J_pt, Cn, m in modes_A:
        if omega_d < 1e-6:
            continue
        env = np.exp(-g * t)
        sin_term = np.sin(omega_d * t)
        cos_term = np.cos(omega_d * t)
        q_dot = V0 * env * (cos_term - (g / omega_d) * sin_term)

        if m == 0:
            v_point += J_pt * q_dot
        else:
            v_point += J_pt * np.cos(m * point_theta) * q_dot

        if m == 0:
            V_volume += Cn * q_dot

    for omega_d, g, V0, J_pt, m in modes_B:
        env = np.exp(-g * t)
        sin_term = np.sin(omega_d * t)
        cos_term = np.cos(omega_d * t)
        q_dot = V0 * env * (cos_term - (g / omega_d) * sin_term)
        v_point += J_pt * np.sin(m * point_theta) * q_dot

    signal = alpha * V_volume + (1.0 - alpha) * v_point

    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = signal / peak * 0.95
    signal = np.clip(signal, -1.0, 1.0)
    pcm = np.int16(signal * 32767)
    return pcm, sr


def write_wav(path, pcm, sr):
    """Запись моно 16-бит WAV без внешних библиотек."""
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def f0_to_T(f0, a, rho):
    """T из целевой f01. j01 ≈ 2.4048, f01 ≈ 0.3827 * c / a"""
    c = f0 * a / 0.3827
    T = c * c * rho
    return T, c


# ---------------------------------------------------------------------------
# Генерация 5 тестовых барабанов
# ---------------------------------------------------------------------------

DRUMS = [
    ("test_snare_14",      0.178, 220, 0.26, 32.0, 0.016, 4.5, 5, 4, 0.0),
    ("test_tom_12",        0.152, 160, 0.24, 14.0, 0.018, 3.8, 5, 4, 0.0),
    ("test_kick_20",       0.254,  48, 0.28,  6.5, 0.035, 5.5, 4, 4, 0.0),
    ("test_floor_16",      0.203,  85, 0.25,  9.0, 0.022, 4.2, 5, 4, 0.0),
    ("test_tom_10_bright", 0.127, 210, 0.22, 16.0, 0.014, 3.5, 5, 4, 0.012),
]


def generate_five():
    print("Генерация 5 тестовых барабанов (самостоятельная реализация)\n")
    print(f"{'Имя':<22} {'f0':>6} {'a':>7} {'ρ':>6} {'T':>8} {'c':>7} {'γ':>6}")
    print("-" * 70)
    for name, a, f0, rho, gamma, sigma, f_str, mm, mn, offset in DRUMS:
        T, c = f0_to_T(f0, a, rho)
        print(f"{name:<22} {f0:6.0f} {a:7.3f} {rho:6.2f} {T:8.0f} {c:7.1f} {gamma:6.1f}")
        pcm, sr = synthesize(
            gamma=gamma,
            T=T,
            rho=rho,
            f_strength=f_str,
            duration=2.0,
            sr=44100,
            radius=a,
            max_m=mm,
            max_n=mn,
            sigma=sigma,
            alpha=0.72,
            point_r=a * 0.35,
            point_theta=0.0,
            impact_offset=offset,
        )
        out = f"{name}.wav"
        write_wav(out, pcm, sr)
        print(f"  → {out}")
    print("\nГотово.")


def main():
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
    parser.add_argument("--duration", type=float, default=2.0, help="Длительность, с")
    parser.add_argument("--alpha", type=float, default=0.75, help="Вес объёмной скорости α")
    parser.add_argument("--sigma", type=float, default=0.025, help="Ширина удара, м")
    parser.add_argument("--modes_m", type=int, default=5, help="Макс. m")
    parser.add_argument("--modes_n", type=int, default=4, help="Число n")
    parser.add_argument("-o", "--output", type=str, default="drum.wav", help="Выходной WAV")
    args = parser.parse_args()

    if args.generate5:
        generate_five()
        return

    if None in (args.gamma, args.T, args.rho, args.f):
        parser.error("нужны --gamma --T --rho --f (или --generate5)")

    print(f"c = {math.sqrt(args.T / args.rho):.2f} м/с")
    pcm, sr = synthesize(
        gamma=args.gamma,
        T=args.T,
        rho=args.rho,
        f_strength=args.f,
        duration=args.duration,
        sr=44100,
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

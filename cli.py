import argparse
import math

from modal_core import (
    DEFAULT_ALPHA,
    DEFAULT_DURATION,
    DEFAULT_SR,
    F0_FACTOR,
    synthesize,
    write_wav,
)
from generate_drums import generate_five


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

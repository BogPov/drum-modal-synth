"""
Генерация пяти тестовых барабанов.

"""

from collections import namedtuple

from modal_core import (
    DEFAULT_DURATION,
    DEFAULT_SR,
    f0_to_T,
    synthesize,
    write_wav,
)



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


if __name__ == "__main__":
    generate_five()

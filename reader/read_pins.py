"""Turns a two-channel recording from a USB audio board into impedance. Tested here on made-up signals, not real ones.
Left input = voltage between the two inner pins (after a 10x amplifier). Right input = voltage across a known resistor, which gives the current.
python read_pins.py  -> how steady the reading should be, with guessed noise and pins whose contact drifts."""
import numpy as np
FS, F0, SEC, RS, GAIN = 192000, 10000., 1., 1000., 10.
def impedance(left, right, fs=FS, f0=F0, rs=RS, gain=GAIN):
    """Size of voltage / current at f0, in ohms. A window keeps mains hum and other tones out."""
    n = len(left); ref = np.hanning(n) * np.exp(-2j * np.pi * f0 * np.arange(n) / fs); return abs((left @ ref) / gain / ((right @ ref) / rs))
def fake(z, r, contact=None, noise=30e-6, hum=.02, cmrr_db=70., drive=1.):
    """Made-up recording: z ohms between the inner pins, pins with 'contact' ohms each, 60 Hz hum, amplifier that leaks a little common voltage."""
    t = np.arange(int(FS * SEC)) / FS
    contact = contact or 55 * z          # our gel model: each small pin meets about 55 times more resistance than the gel between the inner pins
    c = contact * (1 + .05 * r.normal(size=2)); i = drive / (4700 + c.sum() + z + RS); s = np.sin(2 * np.pi * F0 * t + r.uniform(0, 6)); common = i * (RS + c[1] + z / 2)
    left = GAIN * (i * z * s + common * 10 ** (-cmrr_db / 20) * s) + hum * np.sin(377 * t) + r.normal(0, noise, len(t)); right = i * RS * s + hum * np.sin(377 * t + 1) + r.normal(0, noise, len(t))
    q = lambda x: np.round(np.clip(x, -1.4, 1.4) * 2 ** 20) / 2 ** 20; return q(left), q(right)
if __name__ == "__main__":
    r = np.random.default_rng(0); print("known 100 ohm, no flaws:", round(impedance(*fake(100., r, noise=0, hum=0, cmrr_db=300)), 3))
    for z in (20., 50., 100.):
        a = np.array([impedance(*fake(z, r)) for _ in range(40)]); b = np.array([impedance(*fake(.98 * z, r, 55 * z)) for _ in range(40)]); print(f"{z:.0f} ohm: repeats within {100 * a.std() / a.mean():.3f}% ; a true -2.00% change reads {100 * (b.mean() / a.mean() - 1):.2f}%")

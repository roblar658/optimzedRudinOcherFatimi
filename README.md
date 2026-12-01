# Auto-ROF — 8 støytyper parallelt (Bilder + Grafer)

Rask, ren NumPy-implementasjon av **Rudin–Osher–Fatemi (ROF)** med automatisk Morozov-tuning, grafisk bildeopplasting, parallell kjøring på **8 ulike støytyper** og interaktiv visning av både **bilder** og **grafer**.

## De 8 støytypene
1. **Gaussian (AWGN)** — Additiv hvit gaussisk støy
2. **Salt & Pepper** — Impulsstøy (tilfeldige 0- og 1-piksler)
3. **Poisson (Shot)** — Foton-/skuddstøy
4. **Speckle (Mult.)** — Multiplikativ støy
5. **Uniform** — Additiv uniform støy
6. **Laplace** — Tung-halet additiv støy
7. **Rayleigh** — Null-sentrert Rayleigh-støy
8. **Periodic + Sensor** — Sinusformet interferens + sensorstøy

## GUI-faner
- **Bilder (8 støytyper):** 4×4-oversikt med støybelagt bilde og Auto-ROF-resultat side om side.
- **Grafer & Resultater:** 2×2-dashboard med:
  1. PSNR-sammenligning (Noisy vs Auto-ROF med `+dB`-gevinst)
  2. Feedback-konvergens ($\sigma_r / \hat{\sigma} \to 1.0$) per syklus
  3. Auto-tunet regulariseringsvekt ($\lambda$) per syklus
  4. Kjøretid per støytype vs. total parallell tid

## Kjøring
```bash
# Start GUI med bildeopplasting, bilder og grafer:
python app_gui.py

# Åpne et spesifikt bilde direkte:
python app_gui.py --image mitt_bilde.png

# Kjør uten GUI og lagre rof_8_noise_results.png + rof_8_noise_graphs.png:
python app_gui.py --no-gui

# Kjør alle 22 tester:
python -m unittest test_rof_denoise.py -v
```

## Skjermbilder

<img width="959" height="560" alt="image" src="https://github.com/user-attachments/assets/dfc48645-971d-4ce3-8f16-40cb214dfd64" />

<img width="959" height="555" alt="image" src="https://github.com/user-attachments/assets/b98fcaec-5914-4e9d-92b1-bbef929f4aae" />

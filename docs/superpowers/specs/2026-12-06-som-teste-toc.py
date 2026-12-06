"""Gera exemplos de 'toc' estilo switch brown para escolher o som do --som-teste."""
import math, random, struct, sys, wave
from pathlib import Path

TAXA = 44100
PICO = 0.2  # mesmo volume do design (20%)
saida = Path(sys.argv[1])
saida.mkdir(parents=True, exist_ok=True)


def toc(freq, dur_ms, tau_tom_ms, tau_ruido_ms, mix_ruido, corte):
    """Um toque: tom grave com decaimento rápido + ruído abafado (passa-baixa)."""
    n = int(TAXA * dur_ms / 1000)
    random.seed(7)
    alfa = 1 - math.exp(-2 * math.pi * corte / TAXA)  # passa-baixa de 1 polo
    filt, amostras = 0.0, []
    for i in range(n):
        t = i / TAXA
        filt += alfa * (random.uniform(-1, 1) - filt)
        tom = math.sin(2 * math.pi * freq * t) * math.exp(-t * 1000 / tau_tom_ms)
        ruido = filt * 4 * math.exp(-t * 1000 / tau_ruido_ms)
        ataque = min(1.0, i / (TAXA * 0.0008))  # 0,8 ms de entrada, evita estalo digital
        amostras.append(ataque * ((1 - mix_ruido) * tom + mix_ruido * ruido))
    return amostras


def sequencia(um_toc, vezes, intervalo_ms):
    vazio = [0.0] * int(TAXA * intervalo_ms / 1000)
    out = []
    for k in range(vezes):
        out += um_toc + (vazio if k < vezes - 1 else [])
    return out


def bipe_atual(freq=1200, dur_ms=350):
    n = int(TAXA * dur_ms / 1000)
    rampa = int(TAXA * 0.005)
    return [math.sin(2 * math.pi * freq * i / TAXA) * min(1, i / rampa, (n - i) / rampa) for i in range(n)]


def salvar(nome, amostras):
    m = max(abs(a) for a in amostras) or 1
    dados = b"".join(struct.pack("<h", int(a / m * PICO * 32767)) for a in amostras)
    with wave.open(str(saida / nome), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(TAXA)
        w.writeframes(dados + b"\0\0" * int(TAXA * 0.15))  # folga no fim
    print(saida / nome)


padrao = toc(freq=300, dur_ms=60, tau_tom_ms=12, tau_ruido_ms=5, mix_ruido=0.45, corte=2500)
grave = toc(freq=180, dur_ms=80, tau_tom_ms=18, tau_ruido_ms=5, mix_ruido=0.35, corte=1500)
seco = toc(freq=420, dur_ms=35, tau_tom_ms=6, tau_ruido_ms=3, mix_ruido=0.6, corte=4000)

salvar("1_um_toc.wav", padrao)
salvar("2_dois_tocs.wav", sequencia(padrao, 2, 90))
salvar("3_tres_tocs.wav", sequencia(padrao, 3, 90))
salvar("4_dois_tocs_grave.wav", sequencia(grave, 2, 100))
salvar("5_dois_tocs_seco.wav", sequencia(seco, 2, 80))
salvar("0_bipe_atual_20pct.wav", bipe_atual())

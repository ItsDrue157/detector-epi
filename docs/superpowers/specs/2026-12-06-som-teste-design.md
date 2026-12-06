# `--som-teste`: bipe a 20% para demonstrações

## Por quê
Apresentação em 2026-12-07: mostrar todas as funcionalidades do detector, incluindo o
alerta sonoro, sem incomodar a sala. Em uso real o bipe alto é o desejado e não muda.

## Objetivo / não-objetivos
- Objetivo: nova flag `--som-teste` que toca o bipe de alerta a ~20% do volume.
- Não-objetivo: mudar o bipe padrão, volume configurável (`--volume N`), outros sons.
- Antiobjetivo: qualquer alteração no comportamento sem argumentos ou com `--sem-som`.

## Abordagens consideradas
1. **WAV só no `--som-teste`** — *escolhida*. Padrão segue com `winsound.Beep(1200, 350)`;
   o teste toca um WAV gerado em memória com amplitude 0.2. Menor mudança, zero risco no padrão.
2. WAV nos três modos — som idêntico entre modos, mas mexe no bipe de produção sem necessidade.
3. `--volume N` — mais flexível, mais coisa para testar; não foi pedido.

## Design
- **Argumentos** (`_ler_argumentos`): `--sem-som` e `--som-teste` num grupo mutuamente
  exclusivo do argparse (passar os dois = erro do argparse).
- **Volume**: `main` traduz as flags para `volume` (float): `0.0` sem som, `0.2` teste,
  `1.0` normal. Constante `VOLUME_TESTE = 0.2` junto das outras constantes.
- **`RegistroOcorrencias`**: troca `som: bool` por `volume: float`; bipa se `volume > 0`
  e não for print forçado, chamando `bipe(volume)`.
- **`bipe(volume=1.0)`**: na thread, `volume >= 1.0` → `winsound.Beep(1200, 350)` (como hoje);
  senão → `winsound.PlaySound(wav, winsound.SND_MEMORY)` com um "toc" estilo switch brown,
  escolhido de ouvido entre exemplos (`1_um_toc.wav`). WAV mono 16 bits, 44,1 kHz, um toque só:
  - duração 60 ms; tom de 300 Hz com decaimento exponencial (τ = 12 ms);
  - ruído branco num passa-baixa de 1 polo (corte 2500 Hz, ganho 4), decaimento τ = 5 ms;
  - mistura 55% tom + 45% ruído; ataque linear de 0,8 ms; seed fixa do ruído;
  - normalizado para pico = `volume` × 32767.
  Gerado com `wave`/`struct`/`math`/`random` (só stdlib), uma vez por volume (cache).
  `SND_MEMORY` não aceita `SND_ASYNC`, mas já roda em thread. Mesmo `except RuntimeError`.
  Referência: script dos exemplos em `docs/superpowers/specs/2026-12-06-som-teste-toc.py`.
- **Docstring/uso** no topo do arquivo e `help` da flag atualizados.
- **Testes**: ajustar `test_registro_csv_intervalo_e_bipe`, `test_registro_nao_reescreve_cabecalho`
  e o teste de argumentos padrão; novos testes para `--som-teste` → volume 0.2, exclusão
  mútua das flags, e o WAV gerado (cabeçalho válido, ~60 ms, pico ≈ 20% do máximo).

## Fica a critério de quem implementar
Nome exato da função que gera o WAV. O volume é relativo ao volume do Windows.
Um toque só é discreto e pode passar despercebido com a sala conversando — aceito pelo usuário.

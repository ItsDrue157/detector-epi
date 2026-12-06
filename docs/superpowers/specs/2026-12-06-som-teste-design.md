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
  senão → `winsound.PlaySound(wav, winsound.SND_MEMORY)` com WAV mono 16 bits, 1200 Hz,
  350 ms, amplitude escalada por `volume`, gerado com `wave`/`struct`/`math` (só stdlib).
  `SND_MEMORY` não aceita `SND_ASYNC`, mas já roda em thread. Mesmo `except RuntimeError`.
- **Docstring/uso** no topo do arquivo e `help` da flag atualizados.
- **Testes**: ajustar `test_registro_csv_intervalo_e_bipe`, `test_registro_nao_reescreve_cabecalho`
  e o teste de argumentos padrão; novos testes para `--som-teste` → volume 0.2, exclusão
  mútua das flags, e o WAV gerado (cabeçalho válido, duração, pico ≈ 20% do máximo).

## Fica a critério de quem implementar
Nome exato da função que gera o WAV; pequena rampa de entrada/saída para evitar estalo.
O volume é relativo ao volume do Windows.

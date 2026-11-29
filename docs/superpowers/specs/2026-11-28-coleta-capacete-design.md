# Coleta do capacete branco no `coleta.py`

## Por quê
O modelo atual (`modelos/epi.pt`) marca "SEM CAPACETE" com a pessoa de costas usando o
capacete branco. O colete já foi resolvido com coleta + re-treino. O capacete precisa do mesmo processo.
Agora dá para fazer isso porque o boné já foi tirado do caminho (`dados_bone/` tem 239 negativos).

## Objetivos
- Gravar e revisar fotos do **capacete branco** (só ele, decidido pelo usuário), no mesmo fluxo do colete.
- Re-treinar com `treinar.py` sem mudar nada no treino.
- Não piorar o colete.

## Fora do escopo
- Outros modelos ou cores de capacete.
- Mudanças no `detectar_epi.py` ou no `treinar.py`.

## Abordagens
- **A) Modo dentro do `coleta.py` (escolhida).** `python coleta.py gravar capacete` / `revisar capacete`.
  O código fica num lugar só (gravar, pular repetidas, split por vídeo, redesenhar, yaml).
  O arquivo cresce para ~380 linhas.
- B) `coleta_capacete.py` separado. É mais simples de ler sozinho, mas repete ~250 linhas e as correções
  precisam ser feitas duas vezes. Descartada.

## Como funciona
**Linha de comando**
```
python coleta.py gravar  [colete|capacete] [câmera]   # padrão: colete, câmera 0
python coleta.py revisar [colete|capacete]
```
Sem EPI, continua igual a hoje (colete). Assim `python coleta.py gravar 1` continua funcionando:
um número é lido como câmera.

**Configuração por EPI** (um dicionário no topo):

| | colete | capacete |
|---|---|---|
| vídeos | `coleta_colete/` | `coleta_capacete/` |
| dados | `dados_colete/` | `dados_capacete/` |
| cenários | os 7 de hoje | `frente`, `costas`, `lado`, `cabeca_baixa` (olhando para baixo/para cima), `pouca_luz`, `sem_capacete` (cabelo ou boné) |
| negativo | `sem_colete` | `sem_capacete` |
| recorte ampliado | pessoa inteira (como hoje) | terço de cima da pessoa (cabeça), com folga |

**Revisão: as duas caixas em toda foto**
- O modelo sugere **capacete (azul)** e **colete (verde)** nos dois modos. A foto salva tem as duas caixas.
  Se a pessoa estiver de colete gravando o capacete e o colete ficasse sem rótulo, o modelo aprenderia
  que o colete é fundo.
- Para aceitar, a foto precisa ter caixa do **EPI do modo**, menos no cenário negativo.
  A caixa do outro EPI é opcional.
- No cenário negativo, o EPI do modo nunca recebe caixa. O outro EPI pode receber.
- `r` pergunta qual redesenhar (`c` = capacete, `v` = colete) e troca só as caixas daquele EPI.
- A caixa amarela (repetida da foto anterior quando o modelo não acha nada) vale para o EPI do modo.
- Capacete: confiança mínima baixa para sugerir (como `CONF_COLETE = 0.02`), porque o modelo atual
  acha pouco o capacete de costas. Caixas sobrepostas são juntadas por IoU, como hoje.
  O `juntar_caixas` (metades do colete aberto) **não** é usado no capacete.

**Dataset**
- `escrever_yaml_treino` passa a incluir `dados_capacete` quando a pasta existe.
- `.gitignore`: `coleta_capacete/` fica fora do git, como `coleta_colete/`.
- `COMO_USAR.md`: um passo novo "coletar o capacete", no mesmo formato do colete.

## Fica a cargo de quem implementar
- Folga exata do recorte da cabeça e a confiança mínima do capacete (ajustar olhando as sugestões).
- Nomes internos das funções.

## Riscos
- Se o modelo quase nunca achar o capacete de costas, a revisão vai ter muito `r`.
  Por isso tem a caixa amarela da foto anterior e o recorte da cabeça.

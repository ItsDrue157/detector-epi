# Frameworks para o treino local (RTX)

Pesquisa de 28/11/2026. O treino roda numa só máquina com RTX, com o YOLO da Ultralytics, e o projeto é dividido pelo git. As regras do dia a dia estão no README, em **Regras do treino (git)**.

## Resumo

| Ferramenta | Para que serve | Roda só local? | Conta/nuvem | Encaixa aqui? |
|---|---|---|---|---|
| **Ultralytics + git** (o que já usamos) | treinar e guardar o `epi.pt` no git | sim | não | **sim, já basta** |
| **MLflow** | painel para comparar treinos (métricas, gráficos, pesos) | sim (`mlflow server` no PC) | não | **sim, a melhor adição** |
| **DVC** | versionar dataset e modelos fora do git | sim (remote numa pasta/HD) | opcional | se o dataset crescer muito |
| **Git LFS** | guardar `.pt` grandes no GitHub sem inchar o repo | não (sobe pro GitHub) | GitHub (10 GiB grátis) | opcional, para o `epi.pt` |
| **Weights & Biases** | painel de treinos (o mais completo) | não (padrão é nuvem) | precisa de conta | menos indicado |
| **ClearML** | tracking, gestão de modelos e da equipe | tem servidor próprio | conta ou servidor | pesado para um TCC |

## Recomendação

1. **Continuar com Ultralytics + git**, seguindo as regras do README: treino só na RTX, sobe só o `epi.pt`, e o resto fica fora do git.
2. **Se quiser comparar treinos com gráficos para o TCC, usar o MLflow local.** Ele tem integração nativa com a Ultralytics, não precisa de conta e roda no próprio PC:
   ```bash
   pip install mlflow
   yolo settings mlflow=True
   mlflow server --backend-store-uri runs/mlflow   # abre o painel em http://127.0.0.1:5000
   ```
   Depois é só treinar normalmente com o `treinar.py`. Cada treino aparece no painel com métricas, gráficos e pesos. Para desligar: `yolo settings mlflow=False`. (`runs/` já está no `.gitignore`.)
3. **DVC só se o repositório ficar pesado.** Hoje o `.git` tem uns 300 MB por causa das fotos e dos modelos antigos. O DVC tira as fotos do git (o git guarda só um "ponteiro" `.dvc`), e elas vão para um HD ou uma pasta compartilhada com `dvc push`/`dvc pull`. A Ultralytics também integra com o DVCLive para registrar os treinos.
4. **Git LFS para o `epi.pt` é opcional.** O arquivo tem uns 20 MB, cabe tranquilo no limite grátis do GitHub (10 GiB de armazenamento e 10 GiB/mês de download). Mas cada versão sobe inteira e conta no limite. Hoje o git normal dá conta.

## Fontes

- [Ultralytics: integração com MLflow](https://docs.ultralytics.com/integrations/mlflow)
- [Ultralytics: integração com DVC](https://docs.ultralytics.com/integrations/dvc)
- [Ultralytics: integração com Weights & Biases](https://docs.ultralytics.com/integrations/weights-biases)
- [Ultralytics: lista de integrações](https://docs.ultralytics.com/integrations)
- [DVC no PyPI](https://pypi.org/project/dvc/)
- [GitHub: sobre o Git LFS](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage)
- [GitHub: cobrança do Git LFS](https://docs.github.com/en/billing/concepts/product-billing/git-lfs)

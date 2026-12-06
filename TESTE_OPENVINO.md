# Testar o OpenVINO (branch `feat/openvino`)

Numa pasta separada, sem mexer na sua cópia atual. Comandos para o terminal do Windows.

```bash
git clone -b feat/openvino https://github.com/ItsDrue157/detector-epi.git detector-epi-openvino
cd detector-epi-openvino
python -m venv venv
venv\Scripts\activate
pip install -r programa/requirements.txt
```

Rodar e comparar o FPS (aparece no canto da janela):

```bash
python programa/detectar_epi.py --som-teste                  # OpenVINO
python programa/detectar_epi.py --som-teste --sem-openvino   # PyTorch, como era antes
```

- Na primeira execução ele exporta os modelos para OpenVINO (alguns segundos). Nas próximas, já abre direto.
- No terminal, a linha `Rodando na CPU (OpenVINO)` confirma o motor.
- O que conferir: o FPS deve subir de ~25 para ~40 e as detecções devem continuar iguais.
- Para apagar o teste, é só apagar a pasta `detector-epi-openvino`.

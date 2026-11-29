# Detector de EPI com YOLO (capacete e colete)

Projeto de TCC que verifica em tempo real, pela webcam, vídeo, foto ou câmera IP, se cada pessoa está usando **capacete** e **colete**. Quem estiver sem EPI fica com a caixa vermelha e gera um alerta (bipe, foto e registro em CSV). O modelo é um YOLO26s treinado num dataset brasileiro de EPI e re-treinado com fotos coletadas pelo grupo (boné, colete padrão e capacete branco).

```
detector_epi/
├── programa/   código, modelos e requirements (detectar, coletar, treinar)
└── dados/      datasets de treino, vídeos da coleta, saídas de treino e material do TCC
```

- **Como instalar, rodar, coletar e treinar:** [programa/README.md](programa/README.md)
- **O que tem nos dados e resultados dos re-treinos:** [dados/README.md](dados/README.md)

Licença: código e modelos da Ultralytics sob AGPL-3.0; dataset base [epi-d4clr](https://universe.roboflow.com/anderson-vlsev/epi-d4clr) sob CC BY 4.0.

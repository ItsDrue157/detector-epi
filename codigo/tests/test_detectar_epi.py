import hashlib, io, struct, sys, types, wave
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import detectar_epi as de
from detectar_epi import Deteccao, StatusPessoa, avaliar_pessoas, categoria_da_classe, processar_frame

AMBOS = {"capacete", "colete"}

def det(cat, x1, y1, x2, y2, conf=0.9, nome=None):
    return Deteccao(np.array([x1, y1, x2, y2], dtype=np.float32), conf, cat, nome or cat)

def md5(frame):
    return hashlib.md5(frame.tobytes()).hexdigest()

PESSOA = det("pessoa", 100, 100, 200, 300)
CAPACETE = det("capacete", 140, 100, 160, 120, nome="helmet")
COLETE = det("colete", 130, 180, 170, 220, nome="vest")

@pytest.mark.parametrize("nome,esperado", [
    ("helmet", "capacete"), ("NO-Hardhat", "sem_capacete"), ("Safety Vest", "colete"),
    ("NO-Safety Vest", "sem_colete"), ("head", None), ("person", "pessoa"),
    ("no_helmet", "sem_capacete"), ("helmet_off", "sem_capacete"), ("vest_off", "sem_colete"),
    ("Hardhat-on", "capacete"), ("without vest", "sem_colete"), ("Person with helmet", "pessoa"),
    ("sem capacete", "sem_capacete"), ("nohelmet", "sem_capacete"), ("novest", "sem_colete"),
    ("Colete", "colete"), ("Balaclava", None),
    # classes do dataset brasileiro (Quadro 9 do TCC) e o "Hardhat" de outros datasets
    ("Capacete", "capacete"), ("colete", "colete"), ("C_eletrica", None), ("Operacional", None),
    ("Hardhat", "capacete")])
def test_categoria_da_classe(nome, esperado):
    assert categoria_da_classe(nome) == esperado


# ---- Casos do Quadro 9 do TCC (seção 4.2) que não estão nos testes acima ------- #
def test_pessoa_sem_nenhum_epi():
    status, orfas = avaliar_pessoas([PESSOA])
    assert status[0].faltando(AMBOS) == ["capacete", "colete"] and orfas == []

def test_colete_no_tronco_da_segunda_pessoa():
    segunda = det("pessoa", 400, 100, 500, 300)
    colete_da_segunda = det("colete", 430, 180, 470, 220)
    status, _ = avaliar_pessoas([PESSOA, segunda, colete_da_segunda])
    assert [s.faltando({"colete"}) for s in status] == [["colete"], []]

def test_capacete_mais_confiante_que_sem_capacete():
    status, _ = avaliar_pessoas([PESSOA, det("capacete", 140, 100, 160, 120, conf=0.8),
                                 det("sem_capacete", 140, 100, 160, 120, conf=0.5)])
    assert status[0].faltando({"capacete"}) == []

def test_exigindo_so_capacete_pessoa_sem_colete_e_conforme():
    status, _ = avaliar_pessoas([PESSOA, CAPACETE])
    assert status[0].faltando({"capacete"}) == [] and status[0].faltando(AMBOS) == ["colete"]

def test_ids_da_categoria():
    assert de.ids_da_categoria({0: "helmet", 1: "person", 2: "Hardhat"}, "capacete") == [0, 2]

def test_pessoa_com_capacete_e_colete():
    status, orfas = avaliar_pessoas([PESSOA, CAPACETE, COLETE])
    assert [s.faltando(AMBOS) for s in status] == [[]] and orfas == []

def test_capacete_fora_da_cabeca_nao_conta():
    status, _ = avaliar_pessoas([PESSOA, det("capacete", 140, 250, 160, 270), COLETE])
    assert status[0].faltando(AMBOS) == ["capacete"]

def test_sem_capacete_mais_confiante_vence():
    status, _ = avaliar_pessoas([PESSOA, det("capacete", 140, 100, 160, 120, conf=0.5),
                                 det("sem_capacete", 140, 100, 160, 120, conf=0.8)])
    assert status[0].faltando({"capacete"}) == ["capacete"]

def test_empate_favorece_com_capacete():
    status, _ = avaliar_pessoas([PESSOA, det("capacete", 140, 100, 160, 120, conf=0.7),
                                 det("sem_capacete", 140, 100, 160, 120, conf=0.7)])
    assert status[0].faltando({"capacete"}) == []

def test_orfas_sao_so_sem_epi_fora_das_pessoas():
    longe_sem = det("sem_capacete", 490, 490, 510, 510)
    _, orfas = avaliar_pessoas([PESSOA, longe_sem, det("capacete", 590, 590, 610, 610)])
    assert orfas == [longe_sem]

def test_epi_conta_para_duas_pessoas_comportamento_atual():
    # Bug 3 da análise, mantido de propósito nesta refatoração.
    vizinha = det("pessoa", 195, 100, 295, 300)
    status, _ = avaliar_pessoas([PESSOA, vizinha, det("capacete", 190, 100, 200, 120)])
    assert [s.faltando({"capacete"}) for s in status] == [[], []]

def test_faltando_respeita_exigir():
    s = StatusPessoa(caixa=PESSOA.caixa, capacete=False, colete=True)
    assert s.faltando({"colete"}) == [] and s.faltando(AMBOS) == ["capacete"]

class FakeDetector:
    def detectar(self, frame):
        uteis = [PESSOA, CAPACETE, det("sem_colete", 590, 590, 610, 610),
                 det("sem_capacete", 690, 590, 710, 610)]
        return uteis, [det("outra", 800, 100, 840, 140, nome="Balaclava")]

def test_contagem_exigindo_so_capacete():
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert tuple(processar_frame(FakeDetector(), frame, {"capacete"})) == (1, 1, 1, 0)

def test_contagem_exigindo_ambos():
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert tuple(processar_frame(FakeDetector(), frame, AMBOS)) == (1, 3, 1, 2)

HASH_DESENHO = "e3f5d9c8fe1cefc5d602dff554b1d367"
HASH_PAUSADO = "a279e7e540a654c66fdb6dcf1d5c698e"

def test_desenho_igual_ao_original():
    frame = np.zeros((720, 1280, 3), np.uint8)
    processar_frame(FakeDetector(), frame, AMBOS)
    de.desenhar_painel(frame, 12.3, 1, 3, AMBOS, True, False)
    assert md5(frame) == HASH_DESENHO

def test_painel_pausado_igual_ao_original():
    frame = np.full((720, 1280, 3), 90, np.uint8)
    de.desenhar_painel(frame, 7.5, 0, 0, {"colete"}, False, True)
    assert md5(frame) == HASH_PAUSADO

def test_registro_csv_intervalo_e_bipe(tmp_path, monkeypatch):
    bipes = []
    monkeypatch.setattr(de, "bipe", lambda volume=1.0: bipes.append(volume))
    reg = de.RegistroOcorrencias(tmp_path, intervalo_s=5.0, volume=0.2)
    frame = np.zeros((10, 10, 3), np.uint8)
    assert reg.registrar(frame, 2, 1, 0) is True
    assert reg.registrar(frame, 2, 1, 0) is False          # dentro do intervalo
    assert reg.registrar(frame, 0, 0, 0, forcar=True) is True
    assert reg.registrar(frame, 2, 1, 0) is False          # bug 2: o forçado zerou o intervalo
    linhas = (tmp_path / "registro.csv").read_text(encoding="utf-8").splitlines()
    assert linhas[0] == "data_hora;pessoas;sem_capacete;sem_colete;imagem"
    assert [l.split(";")[1:4] for l in linhas[1:]] == [["2", "1", "0"], ["0", "0", "0"]]
    assert all((tmp_path / l.split(";")[4]).exists() for l in linhas[1:]) and bipes == [0.2]

def test_registro_nao_reescreve_cabecalho(tmp_path):
    (tmp_path / "registro.csv").write_text("antigo\n", encoding="utf-8")
    de.RegistroOcorrencias(tmp_path, 5.0, volume=0.0)
    assert (tmp_path / "registro.csv").read_text(encoding="utf-8") == "antigo\n"

def test_registro_volume_zero_nao_bipa(tmp_path, monkeypatch):
    bipes = []
    monkeypatch.setattr(de, "bipe", lambda volume=1.0: bipes.append(volume))
    reg = de.RegistroOcorrencias(tmp_path, 5.0, volume=0.0)
    assert reg.registrar(np.zeros((10, 10, 3), np.uint8), 1, 1, 0) is True and bipes == []

def test_tocar_volume_cheio_usa_beep(monkeypatch):
    chamadas = []
    monkeypatch.setattr(de.winsound, "Beep", lambda f, d: chamadas.append(("beep", f, d)))
    monkeypatch.setattr(de.winsound, "PlaySound", lambda s, fl: chamadas.append(("wav", fl)))
    de._tocar(1.0)
    assert chamadas == [("beep", 1200, 350)]

def test_tocar_volume_teste_usa_toc_em_memoria(monkeypatch):
    chamadas = []
    monkeypatch.setattr(de.winsound, "Beep", lambda f, d: chamadas.append("beep"))
    monkeypatch.setattr(de.winsound, "PlaySound", lambda s, fl: chamadas.append((s, fl)))
    de._tocar(0.2)
    assert chamadas == [(de.som_toc(0.2), de.winsound.SND_MEMORY | de.winsound.SND_NODEFAULT)]

def test_tocar_sem_dispositivo_de_som_nao_quebra(monkeypatch):
    def falha(*_):
        raise RuntimeError("sem som")
    monkeypatch.setattr(de.winsound, "Beep", falha)
    monkeypatch.setattr(de.winsound, "PlaySound", falha)
    de._tocar(1.0)
    de._tocar(0.2)

class FakeCap:
    def __init__(self, frames):
        self.frames, self.liberada = list(frames), False
    def read(self):
        return (True, self.frames.pop(0)) if self.frames else (False, None)
    def release(self):
        self.liberada = True

def test_captura_ao_vivo_entrega_frames_e_fim():
    cap = de.CapturaAoVivo(FakeCap(["f1", "f2"]))
    cap.thread.join(timeout=1)                 # a thread leu tudo e parou no fim
    assert cap.read() == (False, None)         # só o estado mais recente fica guardado
    cap.release()
    assert cap.cap.liberada

class FakeArray:
    def __init__(self, v): self.v = np.array(v)
    def cpu(self): return self
    def numpy(self): return self.v

class FakeYOLO:
    """names e caixas dependem do nome do arquivo: 'pessoa' -> só person."""
    chamadas = []
    def __init__(self, caminho):
        self.caminho = caminho
        if "pessoa" in caminho:
            self.names, self.saida = {0: "person"}, ([[100, 100, 200, 300]], [0.8], [0])
        elif "comperson" in caminho:
            self.names = {0: "helmet", 1: "person"}
            self.saida = ([[140, 100, 160, 120], [100, 100, 200, 300]], [0.9, 0.8], [0, 1])
        else:
            self.names = {0: "helmet", 1: "NO-Hardhat", 2: "vest", 3: "Balaclava"}
            self.saida = ([[140, 100, 160, 120], [0, 0, 9, 9], [130, 180, 170, 220], [5, 5, 9, 9]],
                          [0.6, 0.6, 0.9, 0.9], [0, 1, 2, 3])
    def predict(self, frame, **kw):
        FakeYOLO.chamadas.append((self.caminho, kw))
        xyxy, conf, cls = self.saida
        boxes = types.SimpleNamespace(xyxy=FakeArray(xyxy), conf=FakeArray(conf), cls=FakeArray(cls))
        return [types.SimpleNamespace(boxes=boxes)]

@pytest.fixture
def yolo_falso(monkeypatch):
    FakeYOLO.chamadas = []
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))

def perfil_teste(tmp_path, pessoa_a_cada=3, epi_a_cada=1):
    arq = tmp_path / "pessoa.pt"; arq.write_bytes(b"")
    return {"dispositivo": "cpu", "imgsz": 480, "modelo_pessoa": arq, "pessoa_a_cada": pessoa_a_cada,
            "epi_a_cada": epi_a_cada}

def criar_detector(caminho_modelo, perfil, conf_categoria=None):
    # Único ponto que conhece a assinatura do construtor (a Task 4 muda só aqui).
    return de.DetectorEPI(caminho_modelo, perfil, conf_categoria)

def test_detector_filtra_classes_e_confianca(yolo_falso, tmp_path):
    d = criar_detector("epi.pt", perfil_teste(tmp_path), {"capacete": 0.7, "colete": None})
    assert d.classes_usadas == [0, 1, 2]
    uteis, outras = d.detectar(np.zeros((10, 10, 3), np.uint8))
    assert [u.categoria for u in uteis] == ["sem_capacete", "colete", "pessoa"]   # helmet 0.6 < 0.7
    assert [(o.categoria, o.nome) for o in outras] == [("outra", "Balaclava")]
    assert FakeYOLO.chamadas[0][1] == {"conf": de.CONF, "iou": de.IOU, "imgsz": 480, "device": "cpu",
                                       "classes": [0, 1, 2], "verbose": False}

def test_detector_pessoa_a_cada_n_frames(yolo_falso, tmp_path):
    d = criar_detector("epi.pt", perfil_teste(tmp_path, pessoa_a_cada=3))
    resultados = [d.detectar(np.zeros((10, 10, 3), np.uint8))[0] for _ in range(4)]
    assert sum("pessoa.pt" in c for c, _ in FakeYOLO.chamadas) == 2              # frames 0 e 3
    assert all(any(u.categoria == "pessoa" for u in r) for r in resultados)      # 1 e 2 reaproveitam

def test_detector_epi_a_cada_n_frames(yolo_falso, tmp_path):
    d = criar_detector("epi.pt", perfil_teste(tmp_path, pessoa_a_cada=1, epi_a_cada=2))
    resultados = [d.detectar(np.zeros((10, 10, 3), np.uint8))[0] for _ in range(4)]
    assert sum("epi.pt" in c for c, _ in FakeYOLO.chamadas) == 2                  # frames 0 e 2
    assert sum("pessoa.pt" in c for c, _ in FakeYOLO.chamadas) == 4
    # 1 e 3 reaproveitam as caixas de EPI, sem acumular pessoas de um frame para o outro
    assert all([u.categoria for u in r] == ["capacete", "sem_capacete", "colete", "pessoa"] for r in resultados)

def test_modelo_com_pessoa_dispensa_auxiliar(yolo_falso, tmp_path):
    d = criar_detector("epi_comperson.pt", perfil_teste(tmp_path))
    uteis, _ = d.detectar(np.zeros((10, 10, 3), np.uint8))
    assert d.modelo_pessoa is None and [u.categoria for u in uteis] == ["capacete", "pessoa"]

def test_limiar_por_categoria_compara_em_float32(yolo_falso, tmp_path):
    class YOLOFloat32(FakeYOLO):
        def __init__(self, caminho):
            super().__init__(caminho)
            self.names = {0: "helmet"}
            # float32(0.7) < 0.7 é False, mas float(float32(0.7)) < 0.7 é True
            self.saida = ([[140, 100, 160, 120]], np.array([0.7], dtype=np.float32), [0])
    sys.modules["ultralytics"].YOLO = YOLOFloat32
    d = criar_detector("epi.pt", perfil_teste(tmp_path), {"capacete": 0.7})
    uteis, _ = d.detectar(np.zeros((300, 300, 3), np.uint8))
    assert [u.categoria for u in uteis] == ["capacete"]

IMAGEM_REAL = de.DADOS / "datasets" / "colete" / "images" / "val" / "aberto__20261128_182243__000030.jpg"
HASH_REAL = "3e8061dfc62bfc7e5643ade3ce954592"
CONTAGEM_REAL = (1, 1, 1, 0)

@pytest.mark.skipif(not (de.MODELO_EPI.exists() and IMAGEM_REAL.exists()), reason="sem modelo/imagem")
def test_modelo_real_mesmo_resultado():
    import cv2
    detector = criar_detector(de.MODELO_EPI, de.PERFIS["cpu"], {"capacete": de.CONF_CAPACETE, "colete": de.CONF_COLETE})
    frame = cv2.imread(str(IMAGEM_REAL))
    assert tuple(processar_frame(detector, frame, AMBOS)) == CONTAGEM_REAL
    assert md5(frame) == HASH_REAL


def test_cpu_quando_gpu_nao_pedida():
    perfil = de.escolher_dispositivo(False, "x")
    assert perfil["dispositivo"] == "cpu" and perfil["imgsz"] == 480 and perfil["pessoa_a_cada"] == 3


def test_gpu_pedida_sem_cuda_cai_na_cpu(capsys):
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("máquina com CUDA")
    perfil = de.escolher_dispositivo(True, "AVISO: ", cor=str.upper)
    assert perfil["dispositivo"] == "cpu"
    assert "AVISO: PIP INSTALL -R REQUIREMENTS-GPU.TXT" in capsys.readouterr().out


def test_argumentos_padrao():
    a = de._ler_argumentos([])
    assert (a.fonte, a.gpu, a.exigir, a.salvar, a.sem_som, a.som_teste) == \
        ("0", False, ["capacete", "colete"], None, False, False)


@pytest.mark.parametrize("argv,volume", [([], 1.0), (["--sem-som"], 0.0), (["--som-teste"], 0.2)])
def test_volume_do_alerta(argv, volume):
    assert de.volume_do_alerta(de._ler_argumentos(argv)) == volume


def test_sem_som_e_som_teste_juntos_da_erro():
    with pytest.raises(SystemExit):
        de._ler_argumentos(["--sem-som", "--som-teste"])


def _ler_wav(dados):
    with wave.open(io.BytesIO(dados)) as w:
        params = (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes())
        amostras = struct.unpack(f"<{w.getnframes()}h", w.readframes(w.getnframes()))
    return params, amostras


def test_som_toc_formato_e_pico():
    (canais, larg, taxa, n), amostras = _ler_wav(de.som_toc(de.VOLUME_TESTE))
    assert (canais, larg, taxa, n) == (1, 2, 44100, 2646)   # 60 ms
    assert max(abs(a) for a in amostras) == round(0.2 * 32767)
    assert amostras[0] == 0                                  # ataque começa do zero, sem estalo


def test_som_toc_em_cache_e_deterministico():
    assert de.som_toc(0.2) is de.som_toc(0.2)
    de.som_toc.cache_clear()
    a = de.som_toc(0.2)
    de.som_toc.cache_clear()
    assert de.som_toc(0.2) == a


# ---- OpenVINO na CPU ------------------------------------------------------------ #
def _exportador_falso(chamadas):
    def exportar(pt, imgsz):
        chamadas.append((pt, imgsz))
        pasta = pt.with_name(f"{pt.stem}_openvino_model")
        pasta.mkdir()
        (pasta / f"{pt.stem}.xml").write_text("x")
    return exportar

def test_modelo_openvino_exporta_so_na_primeira_vez(tmp_path, monkeypatch):
    pt, chamadas = tmp_path / "m.pt", []
    pt.write_bytes(b"pt")
    monkeypatch.setattr(de, "_exportar_openvino", _exportador_falso(chamadas))
    assert de.modelo_openvino(pt, 480) == tmp_path / "m_openvino_model"
    assert de.modelo_openvino(pt, 480) == tmp_path / "m_openvino_model"
    assert chamadas == [(pt, 480)]

def test_modelo_openvino_reexporta_se_pt_mais_novo(tmp_path, monkeypatch):
    import os
    pt, chamadas = tmp_path / "m.pt", []
    pt.write_bytes(b"pt")
    _exportador_falso([])(pt, 480)
    xml = tmp_path / "m_openvino_model" / "m.xml"
    os.utime(xml, (pt.stat().st_mtime - 60,) * 2)          # exportação velha, .pt re-treinado
    monkeypatch.setattr(de, "_exportar_openvino", _exportador_falso(chamadas))
    assert de.modelo_openvino(pt, 480) == tmp_path / "m_openvino_model" and chamadas == [(pt, 480)]

def test_modelo_openvino_falha_ou_sem_pt_devolve_none(tmp_path, monkeypatch):
    def falha(*_):
        raise RuntimeError("quebrou")
    monkeypatch.setattr(de, "_exportar_openvino", falha)
    pt = tmp_path / "m.pt"
    assert de.modelo_openvino(pt, 480) is None             # .pt não existe
    pt.write_bytes(b"pt")
    assert de.modelo_openvino(pt, 480) is None             # exportação falhou

def test_preparar_openvino_sem_pacote_segue_no_pytorch(monkeypatch):
    monkeypatch.setattr(de.importlib.util, "find_spec", lambda nome: None)
    perfil = {"modelo_pessoa": Path("p.pt"), "imgsz": 480}
    assert de.preparar_openvino(perfil, Path("e.pt")) == Path("e.pt") and perfil["modelo_pessoa"] == Path("p.pt")

def test_preparar_openvino_troca_os_dois_modelos(monkeypatch):
    monkeypatch.setattr(de.importlib.util, "find_spec", lambda nome: object())
    monkeypatch.setattr(de, "modelo_openvino", lambda pt, imgsz: Path(f"{Path(pt).stem}_openvino_model"))
    perfil = {"modelo_pessoa": Path("p.pt"), "imgsz": 480}
    assert de.preparar_openvino(perfil, Path("e.pt")) == Path("e_openvino_model")
    assert perfil["modelo_pessoa"] == Path("p_openvino_model")

def test_sem_openvino_padrao_desligado():
    assert de._ler_argumentos([]).sem_openvino is False and de._ler_argumentos(["--sem-openvino"]).sem_openvino

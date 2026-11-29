import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import coleta
from detectar_epi import DADOS

def test_ler_argumentos_padrao():
    assert coleta.ler_argumentos(["gravar"]) == ("gravar", "colete", "0")

def test_ler_argumentos_camera_sem_epi():
    assert coleta.ler_argumentos(["gravar", "1"]) == ("gravar", "colete", "1")

def test_ler_argumentos_epi_e_camera_em_qualquer_ordem():
    assert coleta.ler_argumentos(["gravar", "capacete", "1"]) == ("gravar", "capacete", "1")
    assert coleta.ler_argumentos(["gravar", "1", "capacete"]) == ("gravar", "capacete", "1")

def test_ler_argumentos_revisar_capacete():
    assert coleta.ler_argumentos(["revisar", "capacete"]) == ("revisar", "capacete", "0")

def test_ler_argumentos_epi_invalido():
    with pytest.raises(SystemExit):
        coleta.ler_argumentos(["gravar", "luva"])

def test_pastas_do_colete():
    c = coleta.EPIS["colete"]
    assert c["videos"] == DADOS / "coleta" / "colete" / "videos"
    assert c["vistas"] == DADOS / "coleta" / "colete" / "vistas.txt"
    assert c["dados"] == DADOS / "datasets" / "colete"
    assert c["negativo"] == "sem_colete"
    assert [n for n, _ in c["cenarios"]] == ["frente", "costas", "lado", "aberto", "bracos", "pouca_luz", "sem_colete"]

def test_cenarios_do_capacete():
    c = coleta.EPIS["capacete"]
    assert [n for n, _ in c["cenarios"]] == ["frente", "costas", "lado", "cabeca_baixa", "pouca_luz", "sem_capacete"]
    assert c["negativo"] == "sem_capacete"
    assert c["dados"] == DADOS / "datasets" / "capacete"

def test_split_do_video(tmp_path):
    for s in ("train", "val"):
        (tmp_path / "images" / s).mkdir(parents=True)
    assert coleta.split_do_video("frente__A", tmp_path) == "train"
    for i in range(4):
        (tmp_path / "images" / "train" / f"frente__A__{i:06d}.jpg").touch()
    assert coleta.split_do_video("frente__A", tmp_path) == "train"   # vídeo já começado
    assert coleta.split_do_video("frente__B", tmp_path) == "val"     # val < 25%


def test_recorte_colete_igual_ao_de_hoje():
    assert coleta.recorte((100, 100, 200, 300), "colete", 640, 480) == (85, 90, 215, 310)

def test_recorte_cabeca_terco_de_cima():
    assert coleta.recorte((100, 100, 200, 400), "capacete", 640, 480) == (85, 70, 215, 200)

def test_recorte_cabeca_nao_sai_da_foto():
    x1, y1, x2, y2 = coleta.recorte((0, 0, 100, 300), "capacete", 640, 480)
    assert (x1, y1) == (0, 0) and x2 <= 640 and y2 <= 480

CLS = {"capacete": 2, "colete": 4}

def test_rotulo_duas_classes():
    caixas = {"capacete": [(0, 0, 100, 50)], "colete": [(0, 100, 200, 300)]}
    linhas = coleta.linhas_rotulo(caixas, CLS, 200, 400, "capacete", False).split("\n")
    assert linhas == ["2 0.250000 0.062500 0.500000 0.125000", "4 0.500000 0.500000 1.000000 0.500000"]

def test_rotulo_negativo_descarta_epi_do_modo():
    caixas = {"capacete": [(0, 0, 100, 50)], "colete": [(0, 100, 200, 300)]}
    assert coleta.linhas_rotulo(caixas, CLS, 200, 400, "capacete", True) == "4 0.500000 0.500000 1.000000 0.500000"

def test_rotulo_vazio():
    assert coleta.linhas_rotulo({"capacete": [], "colete": []}, CLS, 200, 400, "capacete", True) == ""

def test_pode_aceitar():
    so_colete = {"capacete": [], "colete": [(0, 0, 1, 1)]}
    assert not coleta.pode_aceitar(so_colete, "capacete", False)
    assert coleta.pode_aceitar(so_colete, "colete", False)
    assert coleta.pode_aceitar(so_colete, "capacete", True)


def test_yaml_inclui_capacete(tmp_path):
    # as pastas são procuradas ao lado do yaml, não no diretório atual
    for p in ("bone", "capacete"):
        for s in ("train", "val"):
            (tmp_path / p / "images" / s).mkdir(parents=True)
            (tmp_path / p / "images" / s / "x.jpg").touch()
    coleta.escrever_yaml_treino({0: "Capacete", 1: "colete"}, tmp_path / "y.yaml")
    texto = (tmp_path / "y.yaml").read_text(encoding="utf-8")
    assert "  - capacete/images/train" in texto and "  - capacete/images/val" in texto
    assert "colete/images" not in texto
    assert texto.index("bone/images") < texto.index("capacete/images")
    assert "  - original/train/images" in texto


def test_yaml_pula_pasta_sem_fotos(tmp_path, monkeypatch):
    # 1 vídeo por cenário = val vazia; o git não guarda pasta vazia e o YOLO
    # recusa caminho que não existe, então a pasta não pode entrar no yaml.
    monkeypatch.chdir(tmp_path.parent)  # de outra pasta: o yaml acha as fotos pelo próprio caminho
    (tmp_path / "capacete" / "images" / "train").mkdir(parents=True)
    (tmp_path / "capacete" / "images" / "train" / "x.jpg").touch()
    (tmp_path / "capacete" / "images" / "val").mkdir()  # existe, mas vazia
    coleta.escrever_yaml_treino({0: "Capacete", 1: "colete"}, tmp_path / "y.yaml")
    texto = (tmp_path / "y.yaml").read_text(encoding="utf-8")
    assert "  - capacete/images/train" in texto
    assert "capacete/images/val" not in texto
    assert "  - original/valid/images" in texto

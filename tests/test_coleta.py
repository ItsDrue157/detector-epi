import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import coleta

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

def test_pastas_do_colete_nao_mudaram():
    c = coleta.EPIS["colete"]
    assert c["videos"] == Path("coleta_colete/videos")
    assert c["vistas"] == Path("coleta_colete/vistas.txt")
    assert c["dados"] == Path("dados_colete")
    assert c["negativo"] == "sem_colete"
    assert [n for n, _ in c["cenarios"]] == ["frente", "costas", "lado", "aberto", "bracos", "pouca_luz", "sem_colete"]

def test_cenarios_do_capacete():
    c = coleta.EPIS["capacete"]
    assert [n for n, _ in c["cenarios"]] == ["frente", "costas", "lado", "cabeca_baixa", "pouca_luz", "sem_capacete"]
    assert c["negativo"] == "sem_capacete"
    assert c["dados"] == Path("dados_capacete")

def test_split_do_video(tmp_path):
    for s in ("train", "val"):
        (tmp_path / "images" / s).mkdir(parents=True)
    assert coleta.split_do_video("frente__A", tmp_path) == "train"
    for i in range(4):
        (tmp_path / "images" / "train" / f"frente__A__{i:06d}.jpg").touch()
    assert coleta.split_do_video("frente__A", tmp_path) == "train"   # vídeo já começado
    assert coleta.split_do_video("frente__B", tmp_path) == "val"     # val < 25%

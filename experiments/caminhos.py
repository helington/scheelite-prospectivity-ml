"""Caminhos dos artefatos experimentais a partir da raiz do projeto."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
E2 = RESULTS / "E2_preprocessamento"
E3 = RESULTS / "E3_otimizacao"
E4 = RESULTS / "E4_validacao_espacial"
E5 = RESULTS / "E5_limiares"
E6 = RESULTS / "E6_interpretabilidade"
E68 = RESULTS / "E68_modelos_reduzidos"
E7 = RESULTS / "E7_utilidade_pratica"
E8 = RESULTS / "E8_analise_estatistica"
MODELING_NOTEBOOK = ROOT / "notebooks" / "03_Modelagem_Otimizacao.ipynb"


def code_hashes(*scripts):
    paths = [ROOT / "experiments" / script for script in (*scripts, "caminhos.py")]
    return {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [*paths, MODELING_NOTEBOOK]
    }

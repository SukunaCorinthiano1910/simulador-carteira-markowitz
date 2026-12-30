"""Testes do relatório em PDF com uma simulação sintética (sem internet)."""

from __future__ import annotations

import io
from datetime import datetime

import numpy as np
import pandas as pd
import pdfplumber
import pytest

import modulo_carteira as mc
import modulo_relatorio as mr


@pytest.fixture
def simulacao():
    rng = np.random.default_rng(3)
    datas = pd.bdate_range("2025-10-01", periods=250)
    rm = rng.normal(0.0004, 0.01, 250)
    historico = pd.DataFrame({
        "AAAA3": 20 * np.exp(np.cumsum(1.2 * rm + rng.normal(0, 0.01, 250))),
        "BBBB4": 40 * np.exp(np.cumsum(0.6 * rm + rng.normal(0, 0.008, 250))),
        "IBOVESPA": 100_000 * np.exp(np.cumsum(rm)),
    }, index=datas)
    precos = {"AAAA3": float(historico["AAAA3"].iloc[-1]), "BBBB4": float(historico["BBBB4"].iloc[-1])}
    alocacao = mc.alocar(10_000, ["AAAA3", "BBBB4"], [60, 40], precos)
    alocacao.insert(0, "Símbolo", [a + ".SA" for a in alocacao["Ativo"]])
    betas = mc.betas_contra_indice(historico[["AAAA3", "BBBB4"]], historico["IBOVESPA"])
    sim = {"valor": 10_000.0, "fracionario": False, "alocacao": alocacao, "betas": betas,
           "historico": historico, "avisos": ["Aviso de teste."]}
    premissas = dict(mc.PREMISSAS_PADRAO, fonte_rf="teste", fonte_risco_pais="teste")
    tabela = mc.capm_ativos(betas, {"AAAA3": 60.0, "BBBB4": 40.0}, premissas)
    return sim, tabela, premissas


def _texto(pdf_bytes: bytes) -> str:
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        return "\n".join(p.extract_text() or "" for p in pdf.pages)


def test_relatorio_completo(simulacao):
    sim, tabela, premissas = simulacao
    pdf = mr.gerar_relatorio_pdf(sim, tabela, premissas, mc.reta_sml(premissas),
                                 momento=datetime(2026, 10, 11, 15, 0))
    assert pdf[:5] == b"%PDF-"
    texto = _texto(pdf)
    for trecho in ["Relatório de Simulação de Carteira", "11/10/2026 15:00", "1. Resumo",
                   "2. Composição da carteira", "3. Desempenho histórico", "4. Risco de mercado",
                   "5. Custo de capital próprio", "Metodologia e fontes", "Aviso de teste."]:
        assert trecho in texto, trecho
    for n in range(1, 5):                        # 4 figuras, cada uma com legenda numerada
        assert f"Figura {n} –" in texto
    assert "R$ 10.000,00" in texto               # formato brasileiro
    assert "AAAA3" in texto and "CARTEIRA" in texto


def test_relatorio_com_fronteira_de_markowitz(simulacao):
    from modulo_markowitz import OtimizadorMarkowitz
    sim, tabela, premissas = simulacao
    fronteira = OtimizadorMarkowitz(risk_free_rate=0.105).calcular_fronteira_eficiente(
        sim["historico"][["AAAA3", "BBBB4"]], num_simulacoes=300)
    texto = _texto(mr.gerar_relatorio_pdf(sim, tabela, premissas, mc.reta_sml(premissas), fronteira=fronteira))
    assert "6. Fronteira eficiente de Markowitz" in texto
    assert "Figura 5 –" in texto
    assert "Máximo Sharpe" in texto and "Mínima volatilidade" in texto and "Carteira simulada" in texto


def test_carteira_no_plano_coerente_com_otimizador(simulacao):
    sim, _, _ = simulacao
    historico = sim["historico"]
    atual = mr.carteira_no_plano(historico, {"AAAA3": 1.0, "BBBB4": 0.0}, 10.5)
    r = historico["AAAA3"].pct_change().dropna()
    assert atual["retorno"] == pytest.approx(r.mean() * 252 * 100)
    assert atual["volatilidade"] == pytest.approx(r.std() * np.sqrt(252) * 100)
    assert atual["pesos"] == {"AAAA3": 100.0}


def test_relatorio_sem_capm_e_sem_historico(simulacao):
    sim, _, premissas = simulacao
    sim = dict(sim, historico=pd.DataFrame())
    texto = _texto(mr.gerar_relatorio_pdf(sim, pd.DataFrame(), premissas))
    assert "2. Composição da carteira" in texto
    assert "5. Custo de capital próprio" not in texto and "4. Risco de mercado" not in texto
    assert "6. Fronteira eficiente" not in texto


def test_metricas_risco_valores_conhecidos():
    datas = pd.bdate_range("2026-01-01", periods=101)
    # Retornos diários alternando +1% e -1%: volatilidade ≈ 1% × √252
    precos = 100 * np.cumprod([1.0] + [1.01 if i % 2 == 0 else 0.99 for i in range(100)])
    m = mr.metricas_risco(pd.DataFrame({"X": precos}, index=datas), {"X": 1.0})
    assert m["var_diario_pct"] == pytest.approx(1.0, abs=1e-6)
    assert m["cvar_diario_pct"] == pytest.approx(1.0, abs=1e-6)
    assert m["volatilidade_anual_pct"] == pytest.approx(100 * 0.01 * np.sqrt(252) * np.sqrt(100 / 99), rel=1e-3)
    assert m["drawdown_maximo_pct"] < 0


def test_metricas_risco_sem_dados():
    assert mr.metricas_risco(pd.DataFrame({"X": [1.0, 2.0]}), {"Y": 1.0}) is None


def test_formatacao_brasileira():
    assert mr.brl(1234567.891) == "R$ 1.234.567,89"
    assert mr.pct(12.345) == "12,35%"
    assert mr.num(0.5) == "0,50"

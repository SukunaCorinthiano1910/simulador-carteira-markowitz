"""Testes do otimizador e das métricas de risco (sem internet)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from modulo_markowitz import CalculadoraRiscoQuant, OtimizadorMarkowitz


class TestOtimizadorMarkowitz:
    def test_otimizador_basico(self):
        # Gera série sintética de preços com correlação moderada
        np.random.seed(42)
        datas = pd.date_range("2024-01-01", periods=100)
        ret1 = np.random.normal(0.001, 0.02, 100)
        ret2 = np.random.normal(0.0008, 0.015, 100)

        precos1 = 100 * np.cumprod(1 + ret1)
        precos2 = 50 * np.cumprod(1 + ret2)

        df_precos = pd.DataFrame({"ATIVO_A": precos1, "ATIVO_B": precos2}, index=datas)

        otimizador = OtimizadorMarkowitz(risk_free_rate=0.10)
        resultado = otimizador.calcular_fronteira_eficiente(df_precos, num_simulacoes=200)

        assert "ativos" in resultado
        assert len(resultado["ativos"]) == 2
        assert "simulacao_df" in resultado
        assert len(resultado["simulacao_df"]) == 200

        # Verifica Max Sharpe
        max_sharpe = resultado["max_sharpe"]
        assert "retorno" in max_sharpe
        assert "volatilidade" in max_sharpe
        assert "pesos" in max_sharpe
        assert pytest.approx(sum(max_sharpe["pesos"].values()), 1.0) == 100.0

        # Verifica Min Volatilidade
        min_vol = resultado["min_vol"]
        assert min_vol["volatilidade"] <= max_sharpe["volatilidade"]


class TestCalculadoraRiscoQuant:
    def test_metricas_risco(self):
        # 252 retornos diários simulados
        np.random.seed(42)
        retornos = pd.Series(np.random.normal(0.0005, 0.015, 252))

        metricas = CalculadoraRiscoQuant.calcular_metricas(retornos, confianca=0.95)

        assert "VaR Histórico Diário (%)" in metricas
        assert "CVaR Diário (Expected Shortfall) (%)" in metricas
        assert "VaR Paramétrico Diário (%)" in metricas
        assert "Volatilidade Anualizada (%)" in metricas
        assert "Drawdown Máximo Histórico (%)" in metricas

        # CVaR é sempre maior ou igual ao VaR
        assert metricas["CVaR Diário (Expected Shortfall) (%)"] >= metricas["VaR Histórico Diário (%)"] - 0.01


def test_var_parametrico_usa_quantil_normal():
    from scipy.stats import norm
    retornos = pd.Series(np.random.default_rng(0).normal(0.0, 0.01, 500))
    media, desvio = retornos.mean(), retornos.std()
    for conf in (0.90, 0.95, 0.99):
        m = CalculadoraRiscoQuant.calcular_metricas(retornos, confianca=conf)
        esperado = abs(media - norm.ppf(conf) * desvio) * 100
        assert m["VaR Paramétrico Diário (%)"] == pytest.approx(esperado)

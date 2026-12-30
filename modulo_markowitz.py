"""Fronteira eficiente de Markowitz (Monte Carlo e SLSQP) e métricas de risco (VaR, CVaR, drawdown)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm


class OtimizadorMarkowitz:
    """Implementa a Teoria Moderna do Portfólio (Harry Markowitz) e Fronteira Eficiente."""

    def __init__(self, risk_free_rate: float = 0.105):
        # Taxa livre de risco anual padrão (ex: Selic/CDI ~ 10.5% a.a.)
        self.rf = risk_free_rate

    def calcular_fronteira_eficiente(self, precos_df: pd.DataFrame, num_simulacoes: int = 1500) -> dict:
        """Calcula a fronteira eficiente via simulação Monte Carlo e otimização exata via SciPy."""
        retornos_diarios = precos_df.pct_change().dropna()
        if retornos_diarios.empty or len(retornos_diarios.columns) < 2:
            raise ValueError("É necessário pelo menos 2 ativos com dados históricos para otimização.")

        retornos_medios_anuais = retornos_diarios.mean() * 252
        matriz_cov_anual = retornos_diarios.cov() * 252
        num_ativos = len(retornos_diarios.columns)
        ativos = list(retornos_diarios.columns)

        # 1. Simulação de Monte Carlo
        resultados_sim = np.zeros((3, num_simulacoes))
        pesos_sim = []

        np.random.seed(42)
        for i in range(num_simulacoes):
            pesos = np.random.random(num_ativos)
            pesos /= np.sum(pesos)
            pesos_sim.append(pesos)

            ret_port = np.dot(pesos, retornos_medios_anuais)
            vol_port = np.sqrt(np.dot(pesos.T, np.dot(matriz_cov_anual, pesos)))
            sharpe_port = (ret_port - self.rf) / vol_port if vol_port > 0 else 0

            resultados_sim[0, i] = ret_port
            resultados_sim[1, i] = vol_port
            resultados_sim[2, i] = sharpe_port

        # 2. Otimização Exata: Máximo Sharpe Ratio
        def neg_sharpe(pesos):
            r = np.dot(pesos, retornos_medios_anuais)
            v = np.sqrt(np.dot(pesos.T, np.dot(matriz_cov_anual, pesos)))
            return -(r - self.rf) / v if v > 0 else 0

        limites = tuple((0.0, 1.0) for _ in range(num_ativos))
        restricoes = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0})
        pesos_iniciais = np.array([1.0 / num_ativos] * num_ativos)

        otim_sharpe = minimize(neg_sharpe, pesos_iniciais, method='SLSQP', bounds=limites, constraints=restricoes)
        pesos_max_sharpe = otim_sharpe.x if otim_sharpe.success else pesos_sim[np.argmax(resultados_sim[2])]

        ret_max_sharpe = float(np.dot(pesos_max_sharpe, retornos_medios_anuais))
        vol_max_sharpe = float(np.sqrt(np.dot(pesos_max_sharpe.T, np.dot(matriz_cov_anual, pesos_max_sharpe))))
        sharpe_max = (ret_max_sharpe - self.rf) / vol_max_sharpe if vol_max_sharpe > 0 else 0

        # 3. Otimização Exata: Mínima Volatilidade (Menor Risco)
        def portfolio_vol(pesos):
            return np.sqrt(np.dot(pesos.T, np.dot(matriz_cov_anual, pesos)))

        otim_vol = minimize(portfolio_vol, pesos_iniciais, method='SLSQP', bounds=limites, constraints=restricoes)
        pesos_min_vol = otim_vol.x if otim_vol.success else pesos_sim[np.argmin(resultados_sim[1])]

        ret_min_vol = float(np.dot(pesos_min_vol, retornos_medios_anuais))
        vol_min_vol = float(portfolio_vol(pesos_min_vol))
        sharpe_min_vol = (ret_min_vol - self.rf) / vol_min_vol if vol_min_vol > 0 else 0

        df_simulacao = pd.DataFrame({
            "Retorno Esperado (%)": resultados_sim[0] * 100,
            "Volatilidade / Risco (%)": resultados_sim[1] * 100,
            "Índice Sharpe": resultados_sim[2]
        })

        return {
            "ativos": ativos,
            "simulacao_df": df_simulacao,
            "max_sharpe": {
                "retorno": ret_max_sharpe * 100,
                "volatilidade": vol_max_sharpe * 100,
                "sharpe": sharpe_max,
                "pesos": {ativo: round(float(p) * 100, 2) for ativo, p in zip(ativos, pesos_max_sharpe)}
            },
            "min_vol": {
                "retorno": ret_min_vol * 100,
                "volatilidade": vol_min_vol * 100,
                "sharpe": sharpe_min_vol,
                "pesos": {ativo: round(float(p) * 100, 2) for ativo, p in zip(ativos, pesos_min_vol)}
            }
        }


class CalculadoraRiscoQuant:
    """Cálculo de Métricas Quantitativas de Risco (VaR, CVaR, Drawdown) baseadas no MBA de Risco/Econometria."""

    @staticmethod
    def calcular_metricas(retornos_carteira: pd.Series, confianca: float = 0.95) -> dict:
        """Calcula VaR Histórico, VaR Paramétrico, CVaR (Expected Shortfall) e Drawdown Máximo."""
        if retornos_carteira.empty:
            return {}

        ret_clean = retornos_carteira.dropna()
        media = float(ret_clean.mean())
        desvio = float(ret_clean.std())

        # VaR Histórico (1 dia)
        nivel_alpha = (1.0 - confianca) * 100
        var_hist = float(np.percentile(ret_clean, nivel_alpha))

        # CVaR (Expected Shortfall): Média das perdas piores que o VaR
        perdas_cauda = ret_clean[ret_clean <= var_hist]
        cvar = float(perdas_cauda.mean()) if not perdas_cauda.empty else var_hist

        # VaR Paramétrico (Gaussiano)
        z = float(norm.ppf(confianca))  # 95% -> 1.6449, 99% -> 2.3263
        var_param = media - (z * desvio)

        # Drawdown Máximo Acumulado
        curva_acum = (1 + ret_clean).cumprod()
        pico = curva_acum.cummax()
        drawdown = (curva_acum - pico) / pico
        max_drawdown = float(drawdown.min())

        return {
            "VaR Histórico Diário (%)": abs(var_hist) * 100,
            "CVaR Diário (Expected Shortfall) (%)": abs(cvar) * 100,
            "VaR Paramétrico Diário (%)": abs(var_param) * 100,
            "Volatilidade Diária (%)": desvio * 100,
            "Volatilidade Anualizada (%)": desvio * np.sqrt(252) * 100,
            "Drawdown Máximo Histórico (%)": abs(max_drawdown) * 100
        }

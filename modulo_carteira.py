"""Simulação de carteira: alocação de um valor entre ativos e custo de capital (CAPM) de cada um.

CAPM segundo (Assaf Neto, Lima e Araújo, 2008; Damodaran, cap. 7):
- CAPM:                    Ke(US$) = Rf(EUA) + β × prêmio de mercado
- CAPM com risco-país:     Ke(US$) = Rf(EUA) + β × prêmio de mercado + risco-país (EMBI+)
- Ambos convertidos para reais pela diferença de inflação:
      Ke(R$) = (1 + Ke(US$)) × (1 + inflação BR) / (1 + inflação EUA) − 1
Usa a taxa livre de risco americana e não a Selic: a Selic já embute o risco Brasil, e somar o
EMBI+ a ela contaria o mesmo risco duas vezes (dupla contagem apontada por Damodaran).
O Ke da carteira é a média dos Ke ponderada pelos pesos (o CAPM é linear no beta).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

N_ATIVOS = 5
CARTEIRA_PADRAO = [("PETR4", 20.0), ("VALE3", 20.0), ("ITUB4", 20.0), ("BBAS3", 20.0), ("WEGE3", 20.0)]
PREMISSAS_PADRAO = {
    "rf_us_pct": 4.25,           # T-Note de 10 anos
    "premio_mercado_pct": 5.0,   # prêmio de um mercado maduro (Damodaran)
    "risco_pais_pct": 2.0,       # EMBI+ Brasil em % (200 pontos-base)
    "inflacao_br_pct": 4.0,
    "inflacao_us_pct": 2.5,
}


def normalizar_pesos(pesos: list) -> tuple:
    """Pesos em % somando 100. Retorna (pesos normalizados, aviso ou None)."""
    pesos = [max(float(p or 0), 0.0) for p in pesos]
    total = sum(pesos)
    if total <= 0:
        raise ValueError("Informe ao menos um peso maior que zero.")
    if abs(total - 100) < 0.01:
        return pesos, None
    return [100 * p / total for p in pesos], (
        f"Os pesos somavam {total:.1f}%; foram ajustados proporcionalmente para somar 100%.")


def alocar(valor_investimento: float, ativos: list, pesos_pct: list, precos: dict,
           permitir_fracionario: bool = False) -> pd.DataFrame:
    """Distribui o valor entre os ativos. Sem fracionário, compra ações inteiras e mostra a sobra."""
    if valor_investimento <= 0:
        raise ValueError("O valor do investimento deve ser maior que zero.")
    linhas = []
    for ativo, peso in zip(ativos, pesos_pct):
        preco = float(precos.get(ativo) or 0)
        alvo = valor_investimento * peso / 100
        if preco > 0:
            qtd = alvo / preco if permitir_fracionario else math.floor(alvo / preco)
        else:
            qtd = 0
        investido = qtd * preco
        linhas.append({
            "Ativo": ativo, "Peso (%)": peso, "Preço (R$)": preco, "Valor-alvo (R$)": alvo,
            "Quantidade": qtd, "Valor Investido (R$)": investido, "Sobra (R$)": alvo - investido,
        })
    df = pd.DataFrame(linhas)
    total = df["Valor Investido (R$)"].sum()
    df["Peso Efetivo (%)"] = 100 * df["Valor Investido (R$)"] / total if total > 0 else 0.0
    return df


def betas_contra_indice(fechamentos: pd.DataFrame, indice: pd.Series) -> dict:
    """Beta de cada coluna contra o índice: Cov(Ri, Rm) / Var(Rm), com retornos diários alinhados."""
    dados = pd.concat([fechamentos, indice.rename("__indice__")], axis=1).ffill().dropna()
    r = dados.pct_change(fill_method=None).dropna()
    var_m = r["__indice__"].var()
    if not var_m or var_m <= 0:
        raise ValueError("Variância do índice nula: histórico curto demais.")
    return {c: float(r[c].cov(r["__indice__"]) / var_m) for c in fechamentos.columns}


def ke_em_reais(ke_usd_pct: float, inflacao_br_pct: float, inflacao_us_pct: float) -> float:
    return 100 * ((1 + ke_usd_pct / 100) * (1 + inflacao_br_pct / 100) / (1 + inflacao_us_pct / 100) - 1)


def capm_ativos(betas: dict, pesos_pct: dict, premissas: Optional[dict] = None) -> pd.DataFrame:
    """Ke pelo CAPM e pelo CAPM com risco-país, em US$ e R$, por ativo e para a carteira."""
    p = {**PREMISSAS_PADRAO, **(premissas or {})}
    linhas = []
    for ativo, beta in betas.items():
        capm_usd = p["rf_us_pct"] + beta * p["premio_mercado_pct"]
        risco_usd = capm_usd + p["risco_pais_pct"]
        linhas.append({
            "Ativo": ativo, "Beta": beta, "Peso (%)": pesos_pct.get(ativo, 0.0),
            "Ke CAPM (US$ %)": capm_usd,
            "Ke CAPM + Risco-País (US$ %)": risco_usd,
            "Ke CAPM (R$ %)": ke_em_reais(capm_usd, p["inflacao_br_pct"], p["inflacao_us_pct"]),
            "Ke CAPM + Risco-País (R$ %)": ke_em_reais(risco_usd, p["inflacao_br_pct"], p["inflacao_us_pct"]),
        })
    df = pd.DataFrame(linhas)
    if df.empty:
        return df
    w = df["Peso (%)"] / df["Peso (%)"].sum() if df["Peso (%)"].sum() > 0 else 1 / len(df)
    carteira = {"Ativo": "CARTEIRA", "Peso (%)": 100.0, "Beta": float((w * df["Beta"]).sum())}
    for col in [c for c in df.columns if c.startswith("Ke ")]:
        carteira[col] = float((w * df[col]).sum())
    return pd.concat([df, pd.DataFrame([carteira])], ignore_index=True)


def reta_sml(premissas: Optional[dict] = None, beta_max: float = 2.0, pontos: int = 41) -> pd.DataFrame:
    """Security Market Line em R$ com e sem risco-país, para o gráfico."""
    p = {**PREMISSAS_PADRAO, **(premissas or {})}
    betas = np.linspace(0, beta_max, pontos)
    capm = p["rf_us_pct"] + betas * p["premio_mercado_pct"]
    return pd.DataFrame({
        "Beta": np.concatenate([betas, betas]),
        "Ke (R$ % a.a.)": np.concatenate([
            [ke_em_reais(k, p["inflacao_br_pct"], p["inflacao_us_pct"]) for k in capm],
            [ke_em_reais(k + p["risco_pais_pct"], p["inflacao_br_pct"], p["inflacao_us_pct"]) for k in capm],
        ]),
        "Modelo": ["CAPM"] * pontos + ["CAPM + Risco-País"] * pontos,
    })


def premissas_de_mercado() -> dict:
    """Rf (T-Note 10 anos, Yahoo) e risco-país (EMBI+, IPEADATA). Valores padrão se a rede falhar."""
    p = dict(PREMISSAS_PADRAO)
    p["fonte_rf"] = p["fonte_risco_pais"] = "valor padrão"
    try:
        import warnings
        import yfinance as yf
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tnx = yf.Ticker("^TNX").history(period="5d")["Close"].dropna()
        if not tnx.empty:
            p["rf_us_pct"], p["fonte_rf"] = round(float(tnx.iloc[-1]), 2), "T-Note 10 anos (Yahoo)"
    except Exception:
        pass
    try:
        from modulo_risco_soberano import risco_pais_atual_pct
        p["risco_pais_pct"], p["fonte_risco_pais"] = risco_pais_atual_pct()
    except Exception:
        pass
    return p


def matriz_covariancia(fechamentos: pd.DataFrame, periodos_ano: int = 252) -> tuple:
    """Matriz de covariância Σ e de correlação dos retornos diários.

    σᵢⱼ = Σₜ (rᵢₜ − r̄ᵢ)(rⱼₜ − r̄ⱼ) / (n − 1)   (covariância amostral, como em pandas.DataFrame.cov)
    A diagonal é a variância σᵢ². Σ é anualizada multiplicando por `periodos_ano` (252 pregões); a correlação
    ρᵢⱼ = σᵢⱼ / (σᵢ·σⱼ) não muda com a anualização. Retorna (Σ anual, correlação, nº de retornos usados)."""
    retornos = fechamentos.ffill().pct_change(fill_method=None).dropna()
    if retornos.shape[1] < 2 or len(retornos) < 30:
        raise ValueError("A matriz de covariância precisa de ao menos 2 ativos e 30 pregões em comum.")
    return retornos.cov() * periodos_ano, retornos.corr(), len(retornos)


def regressao_mercado(y, x, periodos_ano: int = 252) -> dict:
    """MQO de rᵢ = α + β·rₘ + ε com estatística t e p-valor bicaudal (H₀: β = 0 e H₀: α = 0).

        EP(β) = √(s²/Sxx)    EP(α) = √(s²·(1/n + x̄²/Sxx))    s² = Σε²/(n − 2)
        t = coeficiente / EP     p = 2·P(T > |t|),  T ~ t de Student com n − 2 graus de liberdade"""
    from scipy import stats
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    n = len(y)
    sxx = float(np.sum((x - x.mean()) ** 2))
    beta = float(np.sum((x - x.mean()) * (y - y.mean())) / sxx)
    alfa = float(y.mean() - beta * x.mean())
    residuos = y - alfa - beta * x
    s2 = float(np.sum(residuos ** 2) / (n - 2))
    ep_beta, ep_alfa = (s2 / sxx) ** 0.5, (s2 * (1 / n + x.mean() ** 2 / sxx)) ** 0.5
    t_beta = beta / ep_beta if ep_beta > 0 else float("inf")
    t_alfa = alfa / ep_alfa if ep_alfa > 0 else float("inf")
    return {"t_beta": float(t_beta), "p_beta": float(2 * stats.t.sf(abs(t_beta), n - 2)),
            "alfa_anual_pct": 100 * alfa * periodos_ano, "t_alfa": float(t_alfa),
            "p_alfa": float(2 * stats.t.sf(abs(t_alfa), n - 2)), "gl": n - 2}


def pvalores_correlacao(corr: pd.DataFrame, n: int) -> pd.DataFrame:
    """p-valor de cada correlação (H₀: ρ = 0): t = r·√(n − 2)/√(1 − r²), com n − 2 graus de liberdade."""
    from scipy import stats
    r = corr.values.clip(-0.999999, 0.999999)
    t = r * np.sqrt((n - 2) / (1 - r ** 2))
    p = 2 * stats.t.sf(np.abs(t), n - 2)
    np.fill_diagonal(p, 0.0)
    return pd.DataFrame(p, index=corr.index, columns=corr.columns)


def decompor_risco(fechamentos: pd.DataFrame, pesos: dict, mercado: str = "IBOVESPA",
                   periodos_ano: int = 252) -> dict:
    """Risco sistemático (não diversificável) × específico (diversificável), pelo modelo de índice único:

        σᵢ² = βᵢ²·σₘ² + σ²(εᵢ)      e, para a carteira,      σₚ² = βₚ²·σₘ² + σ²(εₚ)

    βᵢ e σ²(εᵢ) vêm da regressão dos retornos diários do ativo contra o índice; a parte da carteira usa a
    própria série de retornos da carteira (pesos atuais), então σ²(εₚ) já inclui a diversificação entre os
    ativos. Variâncias anualizadas por `periodos_ano`. Retorna {'ativos': DataFrame, 'carteira': dict}."""
    ativos = [a for a in pesos if a in fechamentos.columns and a != mercado]
    if mercado not in fechamentos.columns or not ativos:
        raise ValueError("A decomposição do risco precisa dos ativos e do Ibovespa no histórico.")
    r = fechamentos[ativos + [mercado]].ffill().pct_change(fill_method=None).dropna()
    if len(r) < 30:
        raise ValueError("Histórico insuficiente para separar risco sistemático e específico (mínimo de 30 pregões).")
    w = pd.Series({a: pesos[a] for a in ativos}, dtype=float)
    w = w / w.sum()
    rm = r[mercado]
    var_m = rm.var()

    def separar(serie: pd.Series) -> dict:
        beta = serie.cov(rm) / var_m
        total = serie.var() * periodos_ano
        sistematico = beta ** 2 * var_m * periodos_ano
        return {"beta": float(beta), "var_total": float(total), "var_sistematica": float(sistematico),
                "var_especifica": float(max(total - sistematico, 0.0)),
                "pct_sistematico": float(100 * sistematico / total) if total > 0 else float("nan"),
                **regressao_mercado(serie.values, rm.values, periodos_ano)}

    linhas = []
    for a in ativos:
        d = separar(r[a])
        linhas.append({"Ativo": a, "Peso (%)": 100 * w[a], "Beta": d["beta"],
                       "Volatilidade Total (% a.a.)": 100 * d["var_total"] ** 0.5,
                       "Risco Sistemático (% a.a.)": 100 * d["var_sistematica"] ** 0.5,
                       "Risco Específico (% a.a.)": 100 * d["var_especifica"] ** 0.5,
                       "Sistemático (% da variância)": d["pct_sistematico"],
                       "t (β)": d["t_beta"], "p-valor (β)": d["p_beta"],
                       "Alfa (% a.a.)": d["alfa_anual_pct"], "t (α)": d["t_alfa"], "p-valor (α)": d["p_alfa"]})
    carteira = separar((r[ativos] * w).sum(axis=1))
    carteira["vol_mercado"] = float((var_m * periodos_ano) ** 0.5)
    # risco específico se cada ativo fosse independente dos demais (Σ wᵢ²σ²(εᵢ)): mostra o que a diversificação removeu
    tabela = pd.DataFrame(linhas)
    carteira["var_especifica_sem_diversificar"] = float(
        (w.values ** 2 * (tabela["Risco Específico (% a.a.)"].values / 100) ** 2).sum())
    return {"ativos": tabela, "carteira": carteira, "n": len(r)}


def curva_diversificacao(cov: pd.DataFrame, n_max: int = 30) -> pd.DataFrame:
    """Risco de uma carteira com N ativos de pesos iguais, usando a variância e a covariância médias:

        σₚ²(N) = σ̄²/N + (1 − 1/N)·Cov̄      →  quando N cresce, σₚ² tende a Cov̄ (risco não diversificável)."""
    m = cov.values
    k = len(m)
    var_media = float(np.mean(np.diag(m)))
    cov_media = float((m.sum() - np.trace(m)) / (k * (k - 1))) if k > 1 else 0.0
    n = np.arange(1, n_max + 1)
    var_n = var_media / n + (1 - 1 / n) * cov_media
    return pd.DataFrame({"N": n, "Risco (% a.a.)": 100 * np.sqrt(np.maximum(var_n, 0)),
                         "Piso não diversificável (% a.a.)": 100 * np.sqrt(max(cov_media, 0))})


def simular_monte_carlo(fechamentos: pd.DataFrame, pesos: dict, valor_inicial: float, dias: int = 252,
                        n_sim: int = 5000, usar_tendencia: bool = True, semente: int = 42) -> dict:
    """Monte Carlo do valor da carteira (compra e retenção) com retornos correlacionados.

    Log-retornos diários ~ Normal multivariada(μ, Σ), estimados com o histórico. A correlação entre os ativos
    entra pela decomposição de Cholesky, Σ = L·Lᵀ: rₜ = μ + L·zₜ, com zₜ ~ N(0, I). Cada ativo acumula
    exp(Σ rₜ) e a carteira vale Σ wᵢ·V₀·exp(Σ rᵢₜ). Sem tendência, μ = −σ²/2 (preço esperado constante).
    Retorna percentis por dia, valores finais e as métricas no horizonte."""
    ativos = [a for a in pesos if a in fechamentos.columns]
    lr = np.log(fechamentos[ativos].ffill()).diff().dropna()
    if len(ativos) < 1 or len(lr) < 30:
        raise ValueError("Histórico insuficiente para a simulação (mínimo de 30 pregões).")
    w = np.array([pesos[a] for a in ativos], dtype=float)
    w = w / w.sum()
    cov = lr.cov().values
    mu = lr.mean().values if usar_tendencia else -0.5 * np.diag(cov)
    chol = np.linalg.cholesky(cov + np.eye(len(ativos)) * 1e-12)
    rng = np.random.default_rng(semente)
    acumulado = np.zeros((n_sim, len(ativos)))
    caminhos = np.empty((n_sim, dias + 1))
    caminhos[:, 0] = valor_inicial
    for t in range(1, dias + 1):
        acumulado += mu + rng.standard_normal((n_sim, len(ativos))) @ chol.T
        caminhos[:, t] = valor_inicial * (np.exp(acumulado) @ w)
    finais = caminhos[:, -1]
    percentis = pd.DataFrame({f"p{q:02d}": np.percentile(caminhos, q, axis=0) for q in (5, 25, 50, 75, 95)},
                             index=pd.RangeIndex(0, dias + 1, name="dia"))
    perdas = valor_inicial - finais
    var95 = float(np.percentile(perdas, 95))
    return {
        "percentis": percentis, "finais": finais, "amostra": caminhos[:60], "ativos": ativos, "dias": dias,
        "n_sim": n_sim, "valor_inicial": float(valor_inicial),
        "valor_esperado": float(finais.mean()), "mediana": float(np.median(finais)),
        "prob_perda_pct": float(100 * np.mean(finais < valor_inicial)),
        "var95": var95, "cvar95": float(perdas[perdas >= var95].mean()),
        "retorno_esperado_pct": float(100 * (finais.mean() / valor_inicial - 1)),
        "p05": float(np.percentile(finais, 5)), "p95": float(np.percentile(finais, 95)),
    }

"""Testes do modulo_carteira (sem internet)."""
import numpy as np
import pandas as pd
import pytest

import modulo_carteira as mc


def test_normalizar_pesos_que_ja_somam_100():
    pesos, aviso = mc.normalizar_pesos([20, 20, 20, 20, 20])
    assert pesos == [20, 20, 20, 20, 20] and aviso is None


def test_normalizar_pesos_ajusta_proporcionalmente():
    pesos, aviso = mc.normalizar_pesos([10, 30, 0, None, 10])
    assert pesos == pytest.approx([20, 60, 0, 0, 20])
    assert "ajustados" in aviso


def test_normalizar_pesos_zerados():
    with pytest.raises(ValueError):
        mc.normalizar_pesos([0, 0, None])


def test_alocar_acoes_inteiras_com_sobra():
    df = mc.alocar(10_000, ["A", "B"], [60, 40], {"A": 33.0, "B": 7.0})
    a, b = df.iloc[0], df.iloc[1]
    assert a["Quantidade"] == 181 and a["Valor Investido (R$)"] == pytest.approx(5973.0)   # 6.000 / 33
    assert b["Quantidade"] == 571 and b["Valor Investido (R$)"] == pytest.approx(3997.0)   # 4.000 / 7
    assert df["Sobra (R$)"].sum() == pytest.approx(30.0)
    assert df["Peso Efetivo (%)"].sum() == pytest.approx(100.0)


def test_alocar_fracionario_investe_tudo():
    df = mc.alocar(1_000, ["A"], [100], {"A": 33.0}, permitir_fracionario=True)
    assert df["Valor Investido (R$)"].iloc[0] == pytest.approx(1000.0)
    assert df["Sobra (R$)"].iloc[0] == pytest.approx(0.0)


def test_alocar_ativo_sem_preco_fica_zerado():
    df = mc.alocar(1_000, ["A", "B"], [50, 50], {"A": 10.0})
    assert df.loc[1, "Quantidade"] == 0 and df.loc[1, "Valor Investido (R$)"] == 0


def test_alocar_valor_invalido():
    with pytest.raises(ValueError):
        mc.alocar(0, ["A"], [100], {"A": 10.0})


def test_beta_recupera_valor_conhecido():
    rng = np.random.default_rng(1)
    datas = pd.bdate_range("2024-01-01", periods=300)
    rm = rng.normal(0, 0.01, 300)
    indice = pd.Series(100 * np.exp(np.cumsum(rm)), index=datas)
    acoes = pd.DataFrame({
        "DOBRO": 50 * np.exp(np.cumsum(2.0 * rm)),
        "METADE": 50 * np.exp(np.cumsum(0.5 * rm + rng.normal(0, 0.002, 300))),
    }, index=datas)
    betas = mc.betas_contra_indice(acoes, indice)
    assert betas["DOBRO"] == pytest.approx(2.0, abs=0.1)
    assert betas["METADE"] == pytest.approx(0.5, abs=0.1)


def test_capm_formula_e_conversao_para_reais():
    premissas = {"rf_us_pct": 4.0, "premio_mercado_pct": 5.0, "risco_pais_pct": 2.0,
                 "inflacao_br_pct": 4.0, "inflacao_us_pct": 2.5}
    df = mc.capm_ativos({"X": 1.2}, {"X": 100.0}, premissas).set_index("Ativo")
    x = df.loc["X"]
    assert x["Ke CAPM (US$ %)"] == pytest.approx(10.0)                 # 4 + 1,2 × 5
    assert x["Ke CAPM + Risco-País (US$ %)"] == pytest.approx(12.0)    # + 2
    assert x["Ke CAPM (R$ %)"] == pytest.approx(100 * (1.10 * 1.04 / 1.025 - 1))
    assert x["Ke CAPM + Risco-País (R$ %)"] == pytest.approx(100 * (1.12 * 1.04 / 1.025 - 1))


def test_capm_da_carteira_e_media_ponderada():
    premissas = {"rf_us_pct": 4.0, "premio_mercado_pct": 5.0, "risco_pais_pct": 2.0,
                 "inflacao_br_pct": 2.5, "inflacao_us_pct": 2.5}
    df = mc.capm_ativos({"A": 0.5, "B": 1.5}, {"A": 75.0, "B": 25.0}, premissas).set_index("Ativo")
    cart = df.loc["CARTEIRA"]
    assert cart["Beta"] == pytest.approx(0.75)
    assert cart["Ke CAPM (US$ %)"] == pytest.approx(4 + 0.75 * 5)
    assert cart["Ke CAPM + Risco-País (US$ %)"] == pytest.approx(4 + 0.75 * 5 + 2)


def test_capm_sem_betas():
    assert mc.capm_ativos({}, {}).empty


def test_reta_sml_tem_duas_retas_paralelas():
    sml = mc.reta_sml({"rf_us_pct": 4.0, "premio_mercado_pct": 5.0, "risco_pais_pct": 2.0,
                       "inflacao_br_pct": 2.5, "inflacao_us_pct": 2.5}, beta_max=2.0, pontos=3)
    capm = sml[sml["Modelo"] == "CAPM"]["Ke (R$ % a.a.)"].values
    risco = sml[sml["Modelo"] == "CAPM + Risco-País"]["Ke (R$ % a.a.)"].values
    assert capm == pytest.approx([4, 9, 14])
    assert risco - capm == pytest.approx([2, 2, 2])


def test_matriz_covariancia_confere_com_a_formula():
    import numpy as np
    rng = np.random.default_rng(2)
    datas = pd.bdate_range("2025-01-01", periods=120)
    precos = pd.DataFrame({"A": 10 * np.cumprod(1 + rng.normal(0, 0.01, 120)),
                           "B": 20 * np.cumprod(1 + rng.normal(0, 0.02, 120))}, index=datas)
    cov, corr, n = mc.matriz_covariancia(precos)
    r = precos.pct_change().dropna()
    manual = ((r["A"] - r["A"].mean()) * (r["B"] - r["B"].mean())).sum() / (len(r) - 1) * 252
    assert n == 119
    assert cov.loc["A", "B"] == pytest.approx(manual)
    assert cov.loc["A", "A"] == pytest.approx(r["A"].var() * 252)          # diagonal = variância
    assert cov.loc["A", "B"] == pytest.approx(cov.loc["B", "A"])            # simétrica
    assert corr.loc["A", "B"] == pytest.approx(cov.loc["A", "B"] / np.sqrt(cov.loc["A", "A"] * cov.loc["B", "B"]))
    with pytest.raises(ValueError):
        mc.matriz_covariancia(precos[["A"]])


def test_decompor_risco_e_curva_de_diversificacao():
    import numpy as np
    rng = np.random.default_rng(9)
    n = 2000
    rm = rng.normal(0, 0.012, n)
    retornos = {"IBOVESPA": rm,
                "A": 1.2 * rm + rng.normal(0, 0.010, n),     # β = 1,2 e ruído específico
                "B": 0.5 * rm + rng.normal(0, 0.015, n)}
    datas = pd.bdate_range("2024-01-01", periods=n)
    precos = pd.DataFrame({k: 50 * np.cumprod(1 + v) for k, v in retornos.items()}, index=datas)
    d = mc.decompor_risco(precos, {"A": 60, "B": 40})
    t = d["ativos"].set_index("Ativo")
    assert t.loc["A", "Beta"] == pytest.approx(1.2, abs=0.1)
    assert t.loc["B", "Beta"] == pytest.approx(0.5, abs=0.1)
    # σ² total = sistemático² + específico²
    for a in ("A", "B"):
        assert t.loc[a, "Volatilidade Total (% a.a.)"] ** 2 == pytest.approx(
            t.loc[a, "Risco Sistemático (% a.a.)"] ** 2 + t.loc[a, "Risco Específico (% a.a.)"] ** 2, rel=1e-6)
    c = d["carteira"]
    assert c["var_total"] == pytest.approx(c["var_sistematica"] + c["var_especifica"])
    assert c["beta"] == pytest.approx(0.6 * t.loc["A", "Beta"] + 0.4 * t.loc["B", "Beta"], abs=0.02)
    assert t.loc["A", "Sistemático (% da variância)"] > t.loc["B", "Sistemático (% da variância)"]

    cov, _, _ = mc.matriz_covariancia(precos[["A", "B"]])
    curva = mc.curva_diversificacao(cov, 20)
    assert curva["Risco (% a.a.)"].is_monotonic_decreasing
    assert curva["Risco (% a.a.)"].iloc[-1] > curva["Piso não diversificável (% a.a.)"].iloc[-1]
    with pytest.raises(ValueError):
        mc.decompor_risco(precos[["A", "B"]], {"A": 1, "B": 1})


def test_r2_e_o_quadrado_da_correlacao_com_o_mercado():
    import numpy as np
    rng = np.random.default_rng(4)
    rm = rng.normal(0, 0.012, 500)
    precos = pd.DataFrame({"IBOVESPA": 100 * np.cumprod(1 + rm),
                           "A": 30 * np.cumprod(1 + 0.9 * rm + rng.normal(0, 0.01, 500))},
                          index=pd.bdate_range("2024-01-01", periods=500))
    r = precos.pct_change().dropna()
    r2 = mc.decompor_risco(precos, {"A": 1})["ativos"].set_index("Ativo").loc["A", "Sistemático (% da variância)"]
    assert r2 / 100 == pytest.approx(r["A"].corr(r["IBOVESPA"]) ** 2)


def test_p_valores_da_regressao_e_da_correlacao():
    import numpy as np
    from scipy import stats
    rng = np.random.default_rng(7)
    x = rng.normal(0, 0.01, 300)
    y = 0.8 * x + rng.normal(0, 0.01, 300)
    reg = mc.regressao_mercado(y, x)
    ref = stats.linregress(x, y)                                     # confere com a regressão do scipy
    assert reg["p_beta"] == pytest.approx(ref.pvalue)
    assert reg["t_beta"] == pytest.approx(ref.slope / ref.stderr)
    assert reg["p_beta"] < 0.001
    ruido = mc.regressao_mercado(rng.normal(0, 0.01, 300), x)
    assert ruido["p_beta"] > 0.01
    corr = pd.DataFrame(np.corrcoef([x, y]), index=["x", "y"], columns=["x", "y"])
    p = mc.pvalores_correlacao(corr, 300)
    assert p.loc["x", "y"] == pytest.approx(stats.pearsonr(x, y)[1])


def test_monte_carlo_correlacionado():
    import numpy as np
    rng = np.random.default_rng(3)
    n = 500
    comum = rng.normal(0, 0.01, n)
    precos = pd.DataFrame({"A": 20 * np.exp(np.cumsum(comum + rng.normal(0, 0.005, n))),
                           "B": 40 * np.exp(np.cumsum(comum + rng.normal(0, 0.005, n)))},
                          index=pd.bdate_range("2024-01-01", periods=n))
    mc_ = mc.simular_monte_carlo(precos, {"A": 1, "B": 1}, 10000, dias=63, n_sim=4000, usar_tendencia=False)
    p = mc_["percentis"]
    assert p.loc[0, "p50"] == pytest.approx(10000)
    assert (p["p05"] <= p["p50"]).all() and (p["p50"] <= p["p95"]).all()
    # sem tendência, o valor esperado fica perto do inicial (erro de Monte Carlo < 1%)
    assert mc_["valor_esperado"] == pytest.approx(10000, rel=0.01)
    assert 0 < mc_["prob_perda_pct"] < 100 and mc_["cvar95"] >= mc_["var95"] > 0
    # a correlação simulada reproduz a histórica (via Cholesky)
    lr = np.log(precos).diff().dropna()
    chol = np.linalg.cholesky(lr.cov().values)
    z = np.random.default_rng(0).standard_normal((20000, 2)) @ chol.T
    assert np.corrcoef(z.T)[0, 1] == pytest.approx(lr.corr().iloc[0, 1], abs=0.02)

"""Painéis do Streamlit usados no simulador."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from formatacao import brl, pct
from modulo_carteira import (capm_ativos, curva_diversificacao, decompor_risco, matriz_covariancia,
                             premissas_de_mercado, pvalores_correlacao, reta_sml, simular_monte_carlo)


@st.cache_data(ttl=3600, show_spinner=False)
def premissas_de_mercado_cache() -> dict:
    return premissas_de_mercado()


def posicoes_rotulo(betas: pd.Series, acima: bool) -> list:
    """Rótulos da SML: acima da reta com risco-país e abaixo da reta do CAPM; betas vizinhos alternam
    esquerda/direita para não se sobreporem."""
    ordem = betas.rank(method="first").astype(int)
    vertical = "top" if acima else "bottom"
    return [f"{vertical} {'left' if o % 2 else 'right'}" for o in ordem]


def painel_capm(betas: dict, pesos: dict, chave: str):
    """Premissas editáveis, métricas, gráficos (Ke por ativo e SML) e tabela do CAPM × CAPM com risco-país.
    Retorna (tabela_capm, mercado, premissas_capm, sml); `chave` separa os widgets de cada aba."""
    sml = None
    st.markdown("### 📈 Custo de Capital Próprio: CAPM × CAPM com Risco-País")
    st.latex(r"K_e^{CAPM} = R_f + \beta\,(R_m - R_f) \qquad "
             r"K_e^{CAPM+RP} = R_f + \beta\,(R_m - R_f) + \text{Risco-País}")
    st.caption("Rf e prêmio de mercado dos EUA (benchmark de economia estável), β calculado contra o "
               "Ibovespa em 1 ano e resultado convertido para reais pela diferença de inflação. Não usa a "
               "Selic como Rf: ela já embute o risco Brasil e somar o EMBI+ contaria esse risco duas vezes.")
    mercado = premissas_de_mercado_cache()
    with st.expander("⚙️ Premissas do CAPM (editáveis)", expanded=False):
        col_p1, col_p2, col_p3 = st.columns(3)
        premissas_capm = {
            "rf_us_pct": col_p1.number_input("Rf EUA, T-Note 10 anos (% a.a.)", key=f"{chave}_rf_us_pct", value=float(mercado["rf_us_pct"]),
                                             step=0.05, help=f"Fonte: {mercado['fonte_rf']}"),
            "premio_mercado_pct": col_p1.number_input("Prêmio de mercado (% a.a.)", key=f"{chave}_premio_mercado_pct", value=5.0, step=0.25,
                                                      help="Prêmio de um mercado maduro (Damodaran)"),
            "risco_pais_pct": col_p2.number_input("Risco-país, EMBI+ (% a.a.)", key=f"{chave}_risco_pais_pct", value=float(mercado["risco_pais_pct"]),
                                                  step=0.05, help=f"Fonte: {mercado['fonte_risco_pais']}. 100 pontos = 1%"),
            "inflacao_br_pct": col_p3.number_input("Inflação esperada Brasil (% a.a.)", key=f"{chave}_inflacao_br_pct", value=4.0, step=0.25),
            "inflacao_us_pct": col_p3.number_input("Inflação esperada EUA (% a.a.)", key=f"{chave}_inflacao_us_pct", value=2.5, step=0.25),
        }

    tabela_capm = capm_ativos(betas, pesos, premissas_capm)
    if tabela_capm.empty:
        st.info("Sem histórico suficiente para calcular os betas.")
    else:
        linha_cart = tabela_capm[tabela_capm["Ativo"] == "CARTEIRA"].iloc[0]
        col_k1, col_k2, col_k3 = st.columns(3)
        col_k1.metric("β da carteira", f"{linha_cart['Beta']:.2f}".replace(".", ","))
        col_k2.metric("Ke CAPM (R$)", pct(linha_cart["Ke CAPM (R$ %)"]) + " a.a.")
        col_k3.metric("Ke CAPM + Risco-País (R$)", pct(linha_cart["Ke CAPM + Risco-País (R$ %)"]) + " a.a.",
                      delta=f"+{linha_cart['Ke CAPM + Risco-País (R$ %)'] - linha_cart['Ke CAPM (R$ %)']:.2f}".replace(".", ",")
                      + " p.p. de risco-país", delta_color="off")

        longo = tabela_capm.melt(id_vars=["Ativo", "Beta"],
                                 value_vars=["Ke CAPM (R$ %)", "Ke CAPM + Risco-País (R$ %)"],
                                 var_name="Modelo", value_name="Ke (R$ % a.a.)")
        longo["Modelo"] = longo["Modelo"].map({"Ke CAPM (R$ %)": "CAPM",
                                               "Ke CAPM + Risco-País (R$ %)": "CAPM + Risco-País"})
        # Um gráfico abaixo do outro, em largura total, para ficar legível
        layout_legivel = dict(height=520, font=dict(size=16), title_font=dict(size=20),
                              legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
                              margin=dict(t=90, l=60, r=30, b=60))

        fig_ke = px.bar(longo, x="Ativo", y="Ke (R$ % a.a.)", color="Modelo", barmode="group",
                        text_auto=".1f", title="Distribuição do Custo de Capital por Ativo (Ke em R$ % a.a.)")
        fig_ke.update_traces(textfont_size=15, textposition="outside", cliponaxis=False)
        fig_ke.update_layout(**layout_legivel)
        st.plotly_chart(fig_ke, use_container_width=True, key=f"{chave}_ke")

        sml = reta_sml(premissas_capm, beta_max=max(2.0, float(tabela_capm["Beta"].max()) + 0.2))
        fig_sml = px.line(sml, x="Beta", y="Ke (R$ % a.a.)", color="Modelo",
                          title="Reta do Mercado de Títulos (SML) e posição dos ativos")
        pontos = longo[longo["Ativo"] != "CARTEIRA"]
        for modelo, simbolo in [("CAPM", "circle"), ("CAPM + Risco-País", "diamond")]:
            sel = pontos[pontos["Modelo"] == modelo]
            fig_sml.add_trace(go.Scatter(x=sel["Beta"], y=sel["Ke (R$ % a.a.)"], mode="markers+text",
                                         text=sel["Ativo"], textposition=posicoes_rotulo(sel["Beta"], modelo != "CAPM"), textfont=dict(size=14),
                                         marker=dict(symbol=simbolo, size=13), name=f"Ativos ({modelo})"))
        fig_sml.update_traces(line=dict(width=3), selector=dict(mode="lines"))
        fig_sml.update_layout(**layout_legivel)
        st.plotly_chart(fig_sml, use_container_width=True, key=f"{chave}_sml")

        st.dataframe(
            tabela_capm[["Ativo", "Peso (%)", "Beta", "Ke CAPM (US$ %)", "Ke CAPM + Risco-País (US$ %)",
                         "Ke CAPM (R$ %)", "Ke CAPM + Risco-País (R$ %)"]]
            .style.format({"Peso (%)": "{:.1f}%", "Beta": "{:.2f}", "Ke CAPM (US$ %)": "{:.2f}%",
                           "Ke CAPM + Risco-País (US$ %)": "{:.2f}%", "Ke CAPM (R$ %)": "{:.2f}%",
                           "Ke CAPM + Risco-País (R$ %)": "{:.2f}%"}),
            hide_index=True, use_container_width=True)
        st.caption("Ke é o retorno mínimo que o acionista deve exigir de cada ativo.")
    return tabela_capm, mercado, premissas_capm, sml


CODIGO_COVARIANCIA = """import pandas as pd

# fechamentos: DataFrame com uma coluna por ativo (preços diários de 1 ano)
retornos = fechamentos.pct_change().dropna()          # rᵢₜ = Pₜ / Pₜ₋₁ − 1

# σᵢⱼ = Σₜ (rᵢₜ − r̄ᵢ)(rⱼₜ − r̄ⱼ) / (n − 1)   → covariância amostral
cov_diaria = retornos.cov()
cov_anual = cov_diaria * 252                          # 252 pregões por ano

# ρᵢⱼ = σᵢⱼ / (σᵢ · σⱼ)
correlacao = retornos.corr()

# Risco da carteira: σₚ = √(wᵀ Σ w)
import numpy as np
w = np.array(pesos) / sum(pesos)
vol_carteira = np.sqrt(w @ cov_anual.values @ w)"""


def painel_covariancia(fechamentos: pd.DataFrame, pesos: dict, chave: str):
    """Matriz de covariância Σ (anualizada) e de correlação dos ativos, com a fórmula, os mapas de calor,
    a contribuição de cada ativo para o risco e o código Python."""
    import numpy as np
    st.markdown("### 🧮 Matriz de Covariância e Correlação")
    st.latex(r"\Sigma = \begin{bmatrix} \sigma_1^2 & \sigma_{12} & \cdots & \sigma_{1I} \\ "
             r"\sigma_{21} & \sigma_2^2 & \cdots & \sigma_{2I} \\ \vdots & \vdots & \ddots & \vdots \\ "
             r"\sigma_{I1} & \sigma_{I2} & \cdots & \sigma_I^2 \end{bmatrix} \qquad "
             r"s^2 = \frac{\sum (x - \bar{x})^2}{n - 1} \qquad "
             r"\sigma_{xy} = \frac{\sum_t (x_t - \bar{x})(y_t - \bar{y})}{n - 1} \qquad "
             r"\rho_{xy} = \frac{\sigma_{xy}}{\sigma_x \sigma_y} \qquad \sigma_p = \sqrt{w^\top \Sigma\, w}")
    ativos = [a for a in pesos if a in fechamentos.columns]
    try:
        cov, corr, n = matriz_covariancia(fechamentos[ativos])
    except ValueError as erro:
        st.info(str(erro))
        return
    st.caption(f"Retornos diários de {n} pregões; Σ anualizada (× 252). Diagonal: variância de cada ativo (σᵢ²). "
               "Fora da diagonal: Cov > 0, os ativos andam na mesma direção; Cov < 0, em direções opostas; "
               "Cov ≈ 0, independentes.")

    w = np.array([pesos[a] for a in ativos], dtype=float)
    w = w / w.sum()
    variancia = float(w @ cov.values @ w)
    contribuicao = w * (cov.values @ w) / variancia * 100     # parcela de cada ativo na variância da carteira
    c1, c2, c3 = st.columns(3)
    c1.metric("Volatilidade da carteira (σₚ)", pct(100 * variancia ** 0.5, 2) + " a.a.",
              help="√(wᵀ Σ w) com os pesos atuais")
    vols = np.sqrt(np.diag(cov.values))
    c2.metric("Média ponderada das volatilidades", pct(100 * float(w @ vols), 2) + " a.a.",
              help="Seria o risco se todos os ativos tivessem correlação 1")
    c3.metric("Redução pela diversificação", pct(100 * (1 - variancia ** 0.5 / float(w @ vols)), 1),
              help="Quanto a covariância entre os ativos reduz o risco em relação à média das volatilidades")

    escala = [[0, "#3987e5"], [0.5, "#8a8985"], [1, "#d95926"]]
    for matriz, titulo, formato, sufixo in ((cov, "Matriz de covariância Σ (anualizada)", "{:.4f}", "cov"),
                                            (corr, "Matriz de correlação ρ", "{:.2f}", "corr")):
        limite = float(np.abs(matriz.values).max()) if sufixo == "cov" else 1.0
        fig = go.Figure(go.Heatmap(
            z=matriz.values, x=matriz.columns, y=matriz.index, zmin=-limite, zmax=limite, colorscale=escala,
            text=[[formato.format(v).replace(".", ",") for v in linha] for linha in matriz.values],
            texttemplate="%{text}", textfont=dict(size=13), xgap=2, ygap=2,
            hovertemplate="%{y} × %{x}: %{text}<extra></extra>", colorbar=dict(title="Cov" if sufixo == "cov" else "ρ")))
        fig.update_layout(title=titulo, height=max(380, 70 * len(ativos) + 160), font=dict(size=14),
                          title_font=dict(size=19), margin=dict(t=70, l=70, r=30, b=40))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, use_container_width=True, key=f"{chave}_{sufixo}")

    tabela = pd.DataFrame({"Ativo": ativos, "Peso (%)": 100 * w, "Variância σ² (a.a.)": np.diag(cov.values),
                           "Volatilidade σ (% a.a.)": 100 * vols, "Contribuição para o risco (%)": contribuicao})
    st.dataframe(tabela.style.format({"Peso (%)": lambda v: pct(v, 1),
                                      "Variância σ² (a.a.)": lambda v: f"{v:.4f}".replace(".", ","),
                                      "Volatilidade σ (% a.a.)": lambda v: pct(v, 2),
                                      "Contribuição para o risco (%)": lambda v: pct(v, 1)}),
                 hide_index=True, use_container_width=True)
    st.caption("Contribuição para o risco: parcela da variância da carteira que vem de cada ativo, "
               "wᵢ·(Σw)ᵢ / (wᵀΣw). Um ativo com peso pequeno pode ter contribuição grande se tiver alta covariância "
               "com os demais.")
    with st.expander("🐍 Código Python da matriz de covariância"):
        st.code(CODIGO_COVARIANCIA, language="python")
        st.dataframe(cov.style.format(lambda v: f"{v:.6f}".replace(".", ",")), use_container_width=True)
    with st.expander("📊 p-valor das correlações (H₀: ρ = 0)"):
        st.latex(r"t = \frac{r\sqrt{n-2}}{\sqrt{1-r^2}} \qquad p = 2\,P\left(T_{n-2} > |t|\right)")
        pvals = pvalores_correlacao(corr, n)
        st.dataframe(pvals.style.format(_fmt_p).map(_cor_p), use_container_width=True)
        st.caption(f"{n} retornos diários. p < 0,05: correlação estatisticamente diferente de zero (verde); "
                   "p ≥ 0,05: não dá para afirmar que os ativos andam juntos (pode ser acaso).")
        st.code(CODIGO_P_CORRELACAO, language="python")

    painel_risco_sistematico(fechamentos, pesos, cov, chave)
    painel_monte_carlo(fechamentos, pesos, chave)


def painel_risco_sistematico(fechamentos: pd.DataFrame, pesos: dict, cov: pd.DataFrame, chave: str):
    """Risco não diversificável (sistemático, β·σₘ) × diversificável (específico, σ(ε)) e a curva de
    diversificação σₚ(N)."""
    import numpy as np
    st.markdown("### ⚖️ Risco Não Diversificável × Risco Diversificável")
    st.latex(r"\sigma_i^2 = \underbrace{\beta_i^2\,\sigma_m^2}_{\text{não diversificável}} + "
             r"\underbrace{\sigma^2(\varepsilon_i)}_{\text{diversificável}} \qquad "
             r"\sigma_p^2(N) = \frac{\overline{\sigma^2}}{N} + \left(1 - \frac{1}{N}\right)\overline{\mathrm{Cov}}")
    st.latex(r"R^2 = \frac{\beta_i^2\,\sigma_m^2}{\sigma_i^2} = 1 - \frac{\sum_t \varepsilon_t^2}{\sum_t (r_t - \bar{r})^2}"
             r" = \rho_{i,m}^2 \qquad R^2 \in [0, 1]")
    st.caption("R² (coeficiente de determinação): fração da variância do ativo explicada pelo Ibovespa na regressão "
               "rᵢ = α + β·rₘ + ε. É a parte não diversificável do risco; 1 − R² é a parte diversificável.")
    try:
        d = decompor_risco(fechamentos, pesos)
    except ValueError as erro:
        st.info(str(erro))
        return
    c, tabela = d["carteira"], d["ativos"]
    pct_sist = c["pct_sistematico"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Risco total (σₚ)", pct(100 * c["var_total"] ** 0.5, 2) + " a.a.")
    c2.metric("Não diversificável (sistemático)", pct(100 * c["var_sistematica"] ** 0.5, 2) + " a.a.",
              f"R² = {pct(pct_sist, 1)} da variância", delta_color="off",
              help="βₚ·σₘ: risco de mercado (juros, câmbio, economia), que nenhuma diversificação elimina")
    c3.metric("Diversificável (específico)", pct(100 * c["var_especifica"] ** 0.5, 2) + " a.a.",
              f"{pct(100 - pct_sist, 1)} da variância", delta_color="off",
              help="σ(εₚ): risco próprio das empresas e fundos, que cai ao adicionar ativos pouco correlacionados")
    c4.metric("β da carteira", f"{c['beta']:.2f}".replace(".", ","),
              f"Ibovespa: σₘ = {pct(100 * c['vol_mercado'], 1)} a.a.", delta_color="off")

    barras = pd.concat([tabela[["Ativo", "Sistemático (% da variância)"]],
                        pd.DataFrame([{"Ativo": "CARTEIRA", "Sistemático (% da variância)": pct_sist}])],
                       ignore_index=True)
    barras["Específico (% da variância)"] = 100 - barras["Sistemático (% da variância)"]
    fig = go.Figure()
    for coluna, nome, cor in (("Sistemático (% da variância)", "Não diversificável (sistemático)", "#3987e5"),
                              ("Específico (% da variância)", "Diversificável (específico)", "#d95926")):
        fig.add_trace(go.Bar(y=barras["Ativo"], x=barras[coluna], name=nome, orientation="h", marker_color=cor,
                             text=[pct(v, 0) for v in barras[coluna]], textposition="inside",
                             hovertemplate="%{y}: %{x:.1f}% da variância<extra>" + nome + "</extra>"))
    fig.update_layout(barmode="stack", title="Composição da variância de cada ativo e da carteira",
                      height=max(360, 48 * len(barras) + 160), font=dict(size=14), title_font=dict(size=19),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), xaxis_title="% da variância",
                      margin=dict(t=90, l=70, r=30, b=50), bargap=0.25)
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, use_container_width=True, key=f"{chave}_sistematico")

    curva = curva_diversificacao(cov, 30)
    n_atual = len(cov)
    piso = float(curva["Piso não diversificável (% a.a.)"].iloc[0])
    fig_c = go.Figure()
    fig_c.add_trace(go.Scatter(x=curva["N"], y=curva["Risco (% a.a.)"], mode="lines+markers", name="Risco da carteira",
                               line=dict(color="#3987e5", width=2.4), marker=dict(size=6),
                               hovertemplate="N = %{x}: %{y:.2f}% a.a.<extra></extra>"))
    fig_c.add_hline(y=piso, line=dict(color="#d95926", dash="dash", width=2),
                    annotation_text=f"Piso não diversificável: {pct(piso, 1)} a.a.", annotation_position="top right")
    if n_atual <= 30:
        atual = curva.loc[curva["N"] == n_atual, "Risco (% a.a.)"].iloc[0]
        fig_c.add_trace(go.Scatter(x=[n_atual], y=[atual], mode="markers", name=f"Hoje: {n_atual} ativos",
                                   marker=dict(size=14, color="#d95926", line=dict(color="white", width=2))))
    fig_c.update_layout(title="Curva de diversificação: risco × número de ativos (pesos iguais)", height=440,
                        font=dict(size=14), title_font=dict(size=19), xaxis_title="Número de ativos (N)",
                        yaxis_title="Risco (% a.a.)", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                        margin=dict(t=90, l=60, r=30, b=50))
    st.plotly_chart(fig_c, use_container_width=True, key=f"{chave}_curva_div")

    st.dataframe(tabela.drop(columns=["t (β)", "p-valor (β)", "Alfa (% a.a.)", "t (α)", "p-valor (α)"])
                 .rename(columns={"Sistemático (% da variância)": "R² (% sistemático)"}).style.format({
        "Peso (%)": lambda v: pct(v, 1), "Beta": lambda v: f"{v:.2f}".replace(".", ","),
        "Volatilidade Total (% a.a.)": lambda v: pct(v, 2), "Risco Sistemático (% a.a.)": lambda v: pct(v, 2),
        "Risco Específico (% a.a.)": lambda v: pct(v, 2),
        "R² (% sistemático)": lambda v: pct(v, 1)}), hide_index=True, use_container_width=True)

    st.markdown("#### 📊 Significância estatística (p-valor) da regressão rᵢ = α + β·rₘ + ε")
    st.latex(r"t = \frac{\hat{\beta}}{EP(\hat{\beta})}, \quad EP(\hat{\beta}) = \sqrt{\frac{s^2}{\sum (x-\bar{x})^2}}, "
             r"\quad s^2 = \frac{\sum \varepsilon^2}{n-2} \qquad p = 2\,P\left(T_{n-2} > |t|\right)")
    sig = pd.concat([tabela[["Ativo", "Beta", "t (β)", "p-valor (β)", "Alfa (% a.a.)", "t (α)", "p-valor (α)"]],
                     pd.DataFrame([{"Ativo": "CARTEIRA", "Beta": c["beta"], "t (β)": c["t_beta"],
                                    "p-valor (β)": c["p_beta"], "Alfa (% a.a.)": c["alfa_anual_pct"],
                                    "t (α)": c["t_alfa"], "p-valor (α)": c["p_alfa"]}])], ignore_index=True)
    dec = lambda v: f"{v:.2f}".replace(".", ",")
    st.dataframe(sig.style.format({"Beta": dec, "t (β)": dec, "t (α)": dec, "Alfa (% a.a.)": lambda v: pct(v, 2),
                                   "p-valor (β)": _fmt_p, "p-valor (α)": _fmt_p})
                 .map(_cor_p, subset=["p-valor (β)", "p-valor (α)"]), hide_index=True, use_container_width=True)
    alfas = sig[(sig["p-valor (α)"] < 0.05) & (sig["Ativo"] != "CARTEIRA")]
    texto_alfa = ("Nenhum ativo tem alfa estatisticamente diferente de zero: os retornos acima ou abaixo do previsto "
                  "pelo β podem ser acaso." if alfas.empty else
                  "Alfa significativo (p < 0,05) em " + ", ".join(
                      f"{a} ({pct(v, 1, sinal=True)} a.a.)" for a, v in zip(alfas["Ativo"], alfas["Alfa (% a.a.)"]))
                  + ": retorno acima ou abaixo do explicado pelo mercado que dificilmente é acaso.")
    st.caption(f"H₀: β = 0 (o ativo não acompanha o Ibovespa) e H₀: α = 0 (sem retorno anormal, alfa de Jensen); "
               f"{d['n'] - 2} graus de liberdade. p < 0,05 (verde) rejeita H₀ a 5% de significância; p ≥ 0,05 "
               f"(vermelho) não rejeita. {texto_alfa}")
    with st.expander("🐍 Código Python do p-valor"):
        st.code(CODIGO_P_REGRESSAO, language="python")
    indice_unico = 100 * c["var_especifica_sem_diversificar"] ** 0.5
    w_tab = tabela["Peso (%)"] / 100
    sem_compensar = float((w_tab * tabela["Risco Específico (% a.a.)"]).sum())
    st.caption(
        f"Na carteira, {pct(pct_sist, 1)} da variância é risco de mercado (β × Ibovespa), que só se reduz "
        f"mudando o β (menos ações de beta alto, mais renda fixa). O risco específico medido da carteira é "
        f"{pct(100 * c['var_especifica'] ** 0.5, 2)} a.a.: sem nenhuma compensação entre os ativos "
        f"(Σ wᵢ·σ(εᵢ)) seria {pct(sem_compensar, 2)} a.a., e pelo modelo de índice único, com riscos próprios "
        f"independentes (√Σ wᵢ²·σ²(εᵢ)), {pct(indice_unico, 2)} a.a. Quando o medido fica acima do índice único, "
        f"os ativos têm riscos próprios em comum (mesmo setor ou fator). A curva mostra o efeito de Markowitz: com a variância e a "
        f"covariância médias destes ativos, o risco cai rápido nos primeiros ativos e se aproxima do piso de "
        f"{pct(piso, 1)} a.a., que nenhuma diversificação elimina. Regressão diária de {d['n']} pregões.")


def _fmt_p(p: float) -> str:
    return "< 0,0001" if p < 1e-4 else f"{p:.4f}".replace(".", ",")


def _cor_p(p) -> str:
    try:
        return "color: #1baf7a; font-weight: 600" if float(p) < 0.05 else "color: #e66767"
    except (TypeError, ValueError):
        return ""


CODIGO_P_REGRESSAO = """import numpy as np
from scipy import stats

# y = retornos diários do ativo, x = retornos diários do Ibovespa
n = len(y)
sxx = np.sum((x - x.mean()) ** 2)
beta = np.sum((x - x.mean()) * (y - y.mean())) / sxx
alfa = y.mean() - beta * x.mean()
residuos = y - alfa - beta * x
s2 = np.sum(residuos ** 2) / (n - 2)                    # variância dos resíduos

ep_beta = np.sqrt(s2 / sxx)                             # erro-padrão de β
ep_alfa = np.sqrt(s2 * (1 / n + x.mean() ** 2 / sxx))   # erro-padrão de α

t_beta, t_alfa = beta / ep_beta, alfa / ep_alfa
p_beta = 2 * stats.t.sf(abs(t_beta), n - 2)             # p-valor bicaudal, n − 2 graus de liberdade
p_alfa = 2 * stats.t.sf(abs(t_alfa), n - 2)

# conferência: stats.linregress(x, y).pvalue == p_beta"""

CODIGO_P_CORRELACAO = """import numpy as np
from scipy import stats

r = retornos.corr()                                     # matriz de correlação
n = len(retornos)
t = r * np.sqrt((n - 2) / (1 - r ** 2))
p_valor = 2 * stats.t.sf(np.abs(t), n - 2)              # H0: ρ = 0

# conferência: stats.pearsonr(retornos["A"], retornos["B"]).pvalue"""


CODIGO_MONTE_CARLO = """import numpy as np

lr = np.log(fechamentos).diff().dropna()              # log-retornos diários
mu, cov = lr.mean().values, lr.cov().values           # vetor de médias μ e matriz Σ
L = np.linalg.cholesky(cov)                           # Σ = L·Lᵀ (correlação entre os ativos)
w = pesos / pesos.sum()

rng = np.random.default_rng(42)
acumulado = np.zeros((n_sim, len(w)))
caminhos = np.empty((n_sim, dias + 1)); caminhos[:, 0] = V0
for t in range(1, dias + 1):
    z = rng.standard_normal((n_sim, len(w)))          # choques independentes N(0, 1)
    acumulado += mu + z @ L.T                         # choques correlacionados
    caminhos[:, t] = V0 * (np.exp(acumulado) @ w)     # valor da carteira (compra e retenção)

finais = caminhos[:, -1]
prob_perda = np.mean(finais < V0)
perdas = V0 - finais
var95 = np.percentile(perdas, 95)                     # VaR de Monte Carlo no horizonte
cvar95 = perdas[perdas >= var95].mean()"""


def painel_monte_carlo(fechamentos: pd.DataFrame, pesos: dict, chave: str):
    """Simulação de Monte Carlo do valor futuro da carteira, com choques correlacionados (Cholesky de Σ)."""
    import numpy as np
    st.markdown("### 🎲 Simulação de Monte Carlo do Patrimônio")
    st.latex(r"r_t = \mu + L\,z_t,\quad z_t \sim N(0, I),\quad \Sigma = L L^\top \qquad "
             r"V_T = \sum_i w_i\, V_0\, e^{\sum_{t=1}^{T} r_{i,t}}")
    soma = float(sum(pesos.values()))
    c1, c2, c3, c4 = st.columns(4)
    valor0 = c1.number_input("Valor inicial (R$)", min_value=100.0, step=1000.0, format="%.2f",
                             value=round(soma, 2) if soma > 1000 else 10000.0, key=f"{chave}_mc_valor")
    dias = c2.selectbox("Horizonte", [21, 63, 126, 252], index=3, key=f"{chave}_mc_dias",
                        format_func=lambda d: {21: "1 mês", 63: "3 meses", 126: "6 meses", 252: "1 ano"}[d])
    n_sim = c3.selectbox("Simulações", [1000, 5000, 10000], index=1, key=f"{chave}_mc_n",
                         format_func=lambda n: f"{n:,}".replace(",", "."))
    tendencia = c4.toggle("Usar tendência histórica", value=False, key=f"{chave}_mc_tend",
                          help="Desligado: retorno esperado zero (conservador). Ligado: repete a média de 1 ano, "
                               "que tende a superestimar ativos que subiram muito.")
    try:
        res = simular_monte_carlo(fechamentos, pesos, valor0, dias, n_sim, tendencia)
    except (ValueError, np.linalg.LinAlgError) as erro:
        st.info(f"Simulação indisponível: {erro}")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Valor esperado", brl(res["valor_esperado"]), pct(res["retorno_esperado_pct"], 1, sinal=True))
    m2.metric("Intervalo de 90%", f"{brl(res['p05'])} a {brl(res['p95'])}")
    m3.metric("Probabilidade de perda", pct(res["prob_perda_pct"], 1))
    m4.metric("VaR / CVaR 95% no horizonte", brl(res["var95"]), f"CVaR {brl(res['cvar95'])}",
              delta_color="off", help="Perda que só é superada em 5% dos cenários / perda média nesses 5%")

    p = res["percentis"]
    fig = go.Figure()
    for caminho in res["amostra"]:
        fig.add_trace(go.Scatter(x=p.index, y=caminho, mode="lines", line=dict(color="rgba(138,137,133,0.18)", width=1),
                                 hoverinfo="skip", showlegend=False))
    for baixo, alto, cor, nome in (("p05", "p95", "rgba(57,135,229,0.18)", "Intervalo de 90%"),
                                   ("p25", "p75", "rgba(57,135,229,0.38)", "Intervalo de 50%")):
        fig.add_trace(go.Scatter(x=list(p.index) + list(p.index[::-1]), y=list(p[alto]) + list(p[baixo][::-1]),
                                 fill="toself", fillcolor=cor, line=dict(width=0), name=nome, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=p.index, y=p["p50"], mode="lines", name="Mediana", line=dict(color="#3987e5", width=2.6),
                             hovertemplate="Dia %{x}: R$ %{y:,.2f}<extra>mediana</extra>"))
    fig.add_hline(y=valor0, line=dict(color="rgba(128,128,128,0.8)", dash="dot"), annotation_text="valor inicial")
    fig.update_layout(title=f"{res['n_sim']:,} cenários simulados para {dias} pregões".replace(",", "."), height=520,
                      font=dict(size=14), title_font=dict(size=19), xaxis_title="Pregões à frente",
                      yaxis_title="Valor da carteira (R$)", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      margin=dict(t=90, l=70, r=30, b=50))
    st.plotly_chart(fig, use_container_width=True, key=f"{chave}_mc_caminhos")

    finais = res["finais"]
    fig_h = go.Figure()
    fig_h.add_trace(go.Histogram(x=finais[finais >= valor0], nbinsx=50, name="Ganho", marker_color="#1baf7a"))
    fig_h.add_trace(go.Histogram(x=finais[finais < valor0], nbinsx=50, name="Perda", marker_color="#e34948"))
    fig_h.add_vline(x=valor0 - res["var95"], line=dict(color="#e34948", dash="dash", width=2),
                    annotation_text=f"VaR 95%: {brl(valor0 - res['var95'])}", annotation_position="top left")
    fig_h.update_layout(barmode="overlay", title="Distribuição do valor final da carteira", height=420,
                        font=dict(size=14), title_font=dict(size=19), xaxis_title="Valor final (R$)",
                        yaxis_title="Cenários", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                        margin=dict(t=90, l=70, r=30, b=50))
    st.plotly_chart(fig_h, use_container_width=True, key=f"{chave}_mc_hist")
    st.caption(f"Log-retornos diários ~ Normal multivariada com a média e a matriz Σ de {len(res['ativos'])} ativo(s) "
               "no último ano; a correlação entre eles entra pela decomposição de Cholesky. Compra e retenção, sem "
               "aportes, proventos ou impostos. Caudas reais costumam ser mais pesadas que a normal: trate o VaR "
               "simulado como piso do risco extremo.")
    with st.expander("🐍 Código Python da simulação"):
        st.code(CODIGO_MONTE_CARLO, language="python")

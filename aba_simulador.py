"""Tela do simulador: alocação, CAPM com risco-país, covariância, Markowitz, VaR/CVaR e relatório em PDF."""

from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from modulo_carteira import CARTEIRA_PADRAO, alocar, betas_contra_indice, normalizar_pesos, reta_sml
from modulo_markowitz import CalculadoraRiscoQuant, OtimizadorMarkowitz
from modulo_relatorio import gerar_relatorio_pdf
from paineis import painel_capm, painel_covariancia
from resolver_ticker import resolver_ticker


@st.cache_data(ttl=600, show_spinner=False)
def baixar_fechamentos(tickers: tuple, period: str = "1y") -> pd.DataFrame:
    """Baixa preços de fechamento com colunas na mesma ordem dos tickers informados."""
    dados = yf.download(list(tickers), period=period, progress=False, auto_adjust=True)
    if dados is None or dados.empty:
        return pd.DataFrame()
    fechamentos = dados['Close']
    if isinstance(fechamentos, pd.Series):
        fechamentos = fechamentos.to_frame(name=tickers[0])
    return fechamentos.reindex(columns=[t for t in tickers if t in fechamentos.columns])


@st.cache_data(ttl=600, show_spinner=False)
def simular_carteira(valor: float, ativos: tuple, pesos: tuple, fracionario: bool) -> dict:
    """Resolve os tickers, busca 1 ano de cotações, aloca o valor e calcula os betas contra o Ibovespa."""
    avisos, entradas = [], []
    for ativo, peso in zip(ativos, pesos):
        if not ativo.strip() or peso <= 0:
            continue
        try:
            entradas.append((resolver_ticker(ativo), peso))
        except ValueError as erro:
            avisos.append(f"{ativo}: {erro}")
    if not entradas:
        raise ValueError("Nenhum ativo válido: preencha ao menos um ticker com peso maior que zero.")
    # Ativos repetidos somam os pesos
    agrupado = {}
    for res, peso in entradas:
        chave = res["simbolo"]
        agrupado.setdefault(chave, {"exibicao": res["exibicao"], "peso": 0.0})["peso"] += peso
    simbolos = list(agrupado)
    estrangeiros = [agrupado[s]["exibicao"] for s in simbolos if not s.endswith(".SA")]
    if estrangeiros:
        avisos.append("Cotados em moeda estrangeira (sem conversão para R$): " + ", ".join(estrangeiros))
    pesos_norm, aviso_peso = normalizar_pesos([agrupado[s]["peso"] for s in simbolos])
    if aviso_peso:
        avisos.append(aviso_peso)

    historico = baixar_fechamentos(tuple(simbolos) + ("^BVSP",))
    historico = historico.ffill().dropna() if not historico.empty else historico
    precos = {s: float(historico[s].iloc[-1]) for s in simbolos if not historico.empty and s in historico}
    sem_preco = [agrupado[s]["exibicao"] for s in simbolos if s not in precos]
    if sem_preco:
        avisos.append("Sem cotação no momento: " + ", ".join(sem_preco))

    alocacao = alocar(valor, simbolos, pesos_norm, precos, fracionario)
    alocacao.insert(0, "Símbolo", alocacao["Ativo"])
    alocacao["Ativo"] = [agrupado[s]["exibicao"] for s in simbolos]
    betas = {}
    if not historico.empty and "^BVSP" in historico:
        com_dados = [s for s in simbolos if s in historico]
        betas_sym = betas_contra_indice(historico[com_dados], historico["^BVSP"])
        betas = {agrupado[s]["exibicao"]: b for s, b in betas_sym.items()}
    renomear = {s: agrupado[s]["exibicao"] for s in simbolos}
    renomear["^BVSP"] = "IBOVESPA"
    return {"valor": valor, "fracionario": fracionario, "alocacao": alocacao, "betas": betas,
            "historico": historico.rename(columns=renomear), "avisos": avisos}


def mostrar():
    st.subheader("💼 Simulador de Carteira")
    st.caption("Informe o valor a investir e até 5 ativos com seus pesos. Aceita ticker com ou sem a classe "
               "(BBSE, PETR4) e nome da empresa. Estes ativos valem para toda a aba: alocação, CAPM, "
               "fronteira de Markowitz e VaR.")

    with st.form("form_carteira"):
        col_valor, col_ativos = st.columns([1, 2])
        with col_valor:
            valor_investimento = st.number_input(
                "Valor do investimento (R$):", min_value=100.0, value=10000.0, step=500.0, format="%.2f")
            permitir_fracionario = st.checkbox(
                "Permitir mercado fracionário", value=False,
                help="Desmarcado: compra só ações inteiras e o que sobrar fica em caixa.")
        with col_ativos:
            tabela_entrada = st.data_editor(
                pd.DataFrame(CARTEIRA_PADRAO, columns=["Ativo", "Peso (%)"]),
                num_rows="fixed", hide_index=True, use_container_width=True, key="editor_carteira",
                column_config={
                    "Ativo": st.column_config.TextColumn("Ativo", help="Ex.: PETR4, BBSE, VALE3"),
                    "Peso (%)": st.column_config.NumberColumn("Peso (%)", min_value=0.0, max_value=100.0,
                                                              step=5.0, format="%.1f"),
                },
            )
        simular = st.form_submit_button("▶ Simular carteira", type="primary")

    if simular or "simulacao_carteira" not in st.session_state:
        with st.spinner("Buscando cotações e calculando a carteira..."):
            try:
                st.session_state["simulacao_carteira"] = simular_carteira(
                    valor_investimento,
                    tuple(str(a) for a in tabela_entrada["Ativo"].fillna("")),
                    tuple(float(p) for p in tabela_entrada["Peso (%)"].fillna(0)),
                    permitir_fracionario,
                )
            except ValueError as erro:
                st.error(str(erro))
                st.session_state.pop("simulacao_carteira", None)

    sim = st.session_state.get("simulacao_carteira")
    if sim is None:
        st.info("Ajuste os ativos e clique em **Simular carteira**.")
        df_carteira = pd.DataFrame({"Ativo": [f"{a}.SA" for a, _ in CARTEIRA_PADRAO],
                                    "Valor Total": [p for _, p in CARTEIRA_PADRAO]})
    else:
        for aviso in sim["avisos"]:
            st.warning(aviso)

        alocacao = sim["alocacao"]
        df_carteira = pd.DataFrame({"Ativo": alocacao["Símbolo"], "Valor Total": alocacao["Valor Investido (R$)"]})

        total_investido = float(alocacao["Valor Investido (R$)"].sum())
        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("Valor investido", f"R$ {total_investido:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."))
        col_m2.metric("Sobra em caixa", f"R$ {sim['valor'] - total_investido:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."))
        col_m3.metric("Ativos na carteira", f"{len(alocacao)}")

        col_tabela, col_pie = st.columns([1, 1])
        with col_tabela:
            st.markdown("#### Distribuição da Carteira")
            st.dataframe(
                alocacao[["Ativo", "Peso (%)", "Preço (R$)", "Quantidade", "Valor Investido (R$)", "Peso Efetivo (%)"]]
                .style.format({"Peso (%)": "{:.1f}%", "Preço (R$)": "R$ {:.2f}",
                               "Quantidade": "{:,.2f}" if sim["fracionario"] else "{:,.0f}",
                               "Valor Investido (R$)": "R$ {:,.2f}", "Peso Efetivo (%)": "{:.1f}%"}),
                hide_index=True, use_container_width=True)
            st.caption("Peso efetivo: participação real depois de arredondar para ações inteiras.")
        with col_pie:
            st.markdown("#### Alocação por Ativo")
            if total_investido > 0:
                fig = px.pie(alocacao, values="Valor Investido (R$)", names="Ativo", hole=0.4,
                             title="Distribuição do Patrimônio")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("O valor não é suficiente para comprar nenhuma ação inteira; aumente o valor "
                        "ou permita o fracionário.")

        st.markdown("#### Desempenho Histórico dos Ativos da Carteira (1 Ano)")
        historico = sim["historico"]
        if not historico.empty:
            historico_norm = (historico / historico.iloc[0]) * 100
            fig_line = px.line(historico_norm, title="Rentabilidade Acumulada Normalizada (Base 100) vs IBOVESPA")
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.info("Não foi possível carregar os dados históricos da carteira neste momento.")

        # CAPM e CAPM com risco-país (Assaf Neto, Lima e Araújo, 2008; Damodaran, cap. 7)
        st.markdown("---")

        pesos_efetivos = dict(zip(alocacao["Ativo"], alocacao["Peso (%)"]))
        tabela_capm, mercado, premissas_capm, _ = painel_capm(sim["betas"], pesos_efetivos, "simulador")

        # Matriz de covariância Σ dos ativos simulados (mesmos retornos usados no beta e no Markowitz)
        st.markdown("---")
        painel_covariancia(sim["historico"], pesos_efetivos, "cov_simulador")

    # Fórmulas do MBA aplicadas à carteira: teoria de Markowitz e risco de mercado
    st.markdown("---")
    sub_markowitz, sub_risco, sub_relatorio = st.tabs([
        "📐 Fronteira Eficiente de Markowitz",
        "🛡️ Risco Quantitativo (VaR & CVaR)",
        "📄 Relatório em PDF",
    ])

    with sub_markowitz:
        st.markdown("### 📐 Fronteira Eficiente & Teoria Moderna do Portfólio")
        st.caption("Metodologia quantitativa baseada no livro *Gestão de ativos e carteiras* e *Métodos quantitativos aplicados ao risco*.")

        # Usa os ativos do buscador no cabeçalho da aba
        lista_ativos = list(dict.fromkeys(df_carteira["Ativo"]))
        st.info("Ativos da otimização (definidos no topo da aba): **"
                + ", ".join(a.replace(".SA", "") for a in lista_ativos) + "**")

        if st.button("Calcular Fronteira Eficiente (Simulação Monte Carlo & SLSQP)"):
            with st.spinner("Baixando cotações históricas e simulando 1.500 carteiras..."):
                try:
                    df_cotacoes = baixar_fechamentos(tuple(lista_ativos)).dropna(axis=1, how="all").dropna()
                    if len(df_cotacoes.columns) < 2:
                        st.error("Informe pelo menos 2 ativos válidos com histórico.")
                    else:
                        otimizador = OtimizadorMarkowitz(risk_free_rate=0.105)
                        res_otim = otimizador.calcular_fronteira_eficiente(df_cotacoes, num_simulacoes=1500)

                        # Gráfico da Fronteira Eficiente
                        fig_ef = px.scatter(
                            res_otim["simulacao_df"],
                            x="Volatilidade / Risco (%)",
                            y="Retorno Esperado (%)",
                            color="Índice Sharpe",
                            title="Fronteira Eficiente de Markowitz (Simulações Monte Carlo)",
                            color_continuous_scale="Viridis"
                        )

                        # Destaque Max Sharpe
                        fig_ef.add_trace(go.Scatter(
                            x=[res_otim["max_sharpe"]["volatilidade"]],
                            y=[res_otim["max_sharpe"]["retorno"]],
                            mode="markers+text",
                            name="Máximo Sharpe",
                            text=["⭐ Max Sharpe"],
                            textposition="top center",
                            marker=dict(color="red", size=14, symbol="star")
                        ))

                        # Destaque Min Volatilidade
                        fig_ef.add_trace(go.Scatter(
                            x=[res_otim["min_vol"]["volatilidade"]],
                            y=[res_otim["min_vol"]["retorno"]],
                            mode="markers+text",
                            name="Mínima Volatilidade",
                            text=["🟢 Mínimo Risco"],
                            textposition="bottom center",
                            marker=dict(color="green", size=12, symbol="circle")
                        ))

                        st.plotly_chart(fig_ef, use_container_width=True)

                        # Exibição das Carteiras Ótimas
                        col_o1, col_o2 = st.columns(2)
                        with col_o1:
                            st.markdown("#### ⭐ Carteira de Máximo Sharpe (Melhor Relação Risco-Retorno)")
                            st.metric("Retorno Esperado (a.a.)", f"{res_otim['max_sharpe']['retorno']:.2f}%")
                            st.metric("Volatilidade / Risco (a.a.)", f"{res_otim['max_sharpe']['volatilidade']:.2f}%")
                            st.metric("Índice de Sharpe", f"{res_otim['max_sharpe']['sharpe']:.2f}")

                            st.markdown("**Pesos Recomendados:**")
                            for atv, p in res_otim["max_sharpe"]["pesos"].items():
                                st.write(f"- **{atv}:** {p:.1f}%")

                        with col_o2:
                            st.markdown("#### 🟢 Carteira de Mínima Volatilidade (Menor Risco)")
                            st.metric("Retorno Esperado (a.a.)", f"{res_otim['min_vol']['retorno']:.2f}%")
                            st.metric("Volatilidade / Risco (a.a.)", f"{res_otim['min_vol']['volatilidade']:.2f}%")
                            st.metric("Índice de Sharpe", f"{res_otim['min_vol']['sharpe']:.2f}")

                            st.markdown("**Pesos Recomendados:**")
                            for atv, p in res_otim["min_vol"]["pesos"].items():
                                st.write(f"- **{atv}:** {p:.1f}%")

                except Exception as err:
                    st.error(f"Erro ao calcular fronteira eficiente: {err}")

    with sub_risco:
        st.markdown("### 🛡️ Métricas de Risco de Mercado (VaR, CVaR e Drawdown)")
        st.caption("Fundamentado nos conceitos dos livros *Métodos quantitativos aplicados ao risco* e *Econometria*.")

        conf_sel = st.selectbox("Intervalo de Confiança do VaR:", [95, 99], index=0)
        conf_float = conf_sel / 100.0

        if st.button("Calcular Métricas de Risco da Carteira"):
            with st.spinner("Calculando risco diário e perdas esperadas..."):
                try:
                    df_precos_risco = baixar_fechamentos(tuple(df_carteira['Ativo'])).dropna()
                    retornos_ativos = df_precos_risco.pct_change().dropna()
                    total_v = df_carteira['Valor Total'].sum()
                    if total_v > 0:
                        pesos_atuais = df_carteira.set_index('Ativo')['Valor Total'] / total_v
                    else:
                        pesos_atuais = pd.Series(1.0 / len(df_carteira), index=df_carteira['Ativo'])
                    # Alinha pesos às colunas por ticker (o yfinance pode devolver as colunas em outra ordem)
                    retorno_carteira_diario = retornos_ativos.mul(pesos_atuais, axis=1).sum(axis=1)

                    metricas_risco = CalculadoraRiscoQuant.calcular_metricas(retorno_carteira_diario, confianca=conf_float)

                    col_r1, col_r2, col_r3 = st.columns(3)
                    col_r1.metric(f"VaR Histórico ({conf_sel}%) 1 Dia", f"{metricas_risco['VaR Histórico Diário (%)']:.2f}%")
                    col_r2.metric(f"CVaR / Expected Shortfall ({conf_sel}%)", f"{metricas_risco['CVaR Diário (Expected Shortfall) (%)']:.2f}%")
                    col_r3.metric(f"VaR Paramétrico ({conf_sel}%) 1 Dia", f"{metricas_risco['VaR Paramétrico Diário (%)']:.2f}%")

                    col_r4, col_r5, _ = st.columns(3)
                    col_r4.metric("Volatilidade Anualizada", f"{metricas_risco['Volatilidade Anualizada (%)']:.2f}%")
                    col_r5.metric("Drawdown Máximo Histórico", f"{metricas_risco['Drawdown Máximo Histórico (%)']:.2f}%")

                    fig_hist = px.histogram(
                        retorno_carteira_diario * 100, 
                        nbins=40, 
                        title=f"Distribuição de Retornos Diários da Carteira & Linha de Risco (VaR {conf_sel}%)",
                        labels={"value": "Retorno Diário (%)", "count": "Frequência"}
                    )
                    corte_var = -metricas_risco['VaR Histórico Diário (%)']
                    fig_hist.add_vline(x=corte_var, line_dash="dash", line_color="red", 
                                      annotation_text=f"VaR {conf_sel}% ({corte_var:.2f}%)", annotation_position="top left")
                    st.plotly_chart(fig_hist, use_container_width=True)

                    st.info(f"💡 **Interpretação:** Com {conf_sel}% de confiança estatística, a perda diária máxima esperada da carteira não deve ultrapassar {metricas_risco['VaR Histórico Diário (%)']:.2f}%. Caso ocorra um evento extremo que ultrapasse o VaR, a perda média esperada (CVaR) é de {metricas_risco['CVaR Diário (Expected Shortfall) (%)']:.2f}%.")

                except Exception as err:
                    st.error(f"Erro ao calcular métricas de risco: {err}")

    with sub_relatorio:
        st.markdown("### 📄 Relatório da Simulação em PDF")
        st.caption("Reúne resumo, composição, desempenho, risco (VaR/CVaR), CAPM com risco-país e fronteira "
                   "eficiente de Markowitz, com tabelas "
                   "e figuras numeradas com legendas explicativas. Usa a carteira e as premissas do CAPM "
                   "simuladas acima.")
        if sim is None:
            st.info("Simule a carteira no topo da aba para gerar o relatório.")
        else:
            if st.button("📝 Gerar relatório em PDF", key="btn_relatorio_pdf"):
                with st.spinner("Montando gráficos e páginas do relatório..."):
                    try:
                        sml_relatorio = reta_sml(premissas_capm, beta_max=max(
                            2.0, float(tabela_capm["Beta"].max()) + 0.2)) if not tabela_capm.empty else None
                        ativos_fronteira = [a for a in sim["alocacao"]["Ativo"] if a in sim["historico"].columns]
                        fronteira = None
                        if len(ativos_fronteira) >= 2:
                            fronteira = OtimizadorMarkowitz(risk_free_rate=0.105).calcular_fronteira_eficiente(
                                sim["historico"][ativos_fronteira], num_simulacoes=1500)
                        st.session_state["relatorio_pdf"] = gerar_relatorio_pdf(
                            sim, tabela_capm, {**mercado, **premissas_capm}, sml_relatorio,
                            fronteira=fronteira, rf_markowitz_pct=10.5)
                    except Exception as erro:
                        st.error(f"Não foi possível gerar o relatório: {erro}")
            if st.session_state.get("relatorio_pdf"):
                st.success("Relatório pronto.")
                st.download_button(
                    "⬇️ Baixar relatório (PDF)", data=st.session_state["relatorio_pdf"],
                    file_name=f"relatorio_carteira_{date.today():%Y-%m-%d}.pdf", mime="application/pdf",
                    key="download_relatorio_pdf")

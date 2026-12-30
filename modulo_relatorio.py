"""Relatório em PDF da carteira, com figuras numeradas e legendas explicativas.

Gráficos feitos com matplotlib (os do plotly exigiriam um programa externo para virar imagem).
"""

from __future__ import annotations

import io
import os
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from fpdf import FPDF  # noqa: E402

PASTA_FONTES = "/usr/share/fonts/truetype/dejavu"
CORES = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#7f7f7f"]
AVISO = ("Análise educacional baseada em dados históricos do Yahoo Finance; não constitui recomendação "
         "de investimento. Rentabilidade passada não garante rentabilidade futura.")


def brl(valor: float) -> str:
    texto = f"{abs(valor):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{'-' if valor < 0 else ''}R$ {texto}"


def pct(valor: float, casas: int = 2) -> str:
    return f"{valor:.{casas}f}%".replace(".", ",")


def num(valor: float, casas: int = 2) -> str:
    return f"{valor:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def retornos_carteira(historico: pd.DataFrame, pesos: dict) -> Optional[pd.Series]:
    """Retornos diários da carteira com os pesos dados (normalizados); None se faltar histórico."""
    colunas = [a for a in pesos if a in historico.columns]
    if not colunas:
        return None
    w = pd.Series({a: pesos[a] for a in colunas}, dtype=float)
    if w.sum() <= 0:
        return None
    w = w / w.sum()
    r = historico[colunas].ffill().pct_change(fill_method=None).dropna()
    if len(r) < 30:
        return None
    return (r * w).sum(axis=1)


def metricas_risco(historico: pd.DataFrame, pesos: dict, confianca: float = 0.95) -> Optional[dict]:
    """VaR e CVaR históricos diários, volatilidade anualizada e queda máxima da carteira."""
    rc = retornos_carteira(historico, pesos)
    if rc is None:
        return None
    corte = np.quantile(rc, 1 - confianca)
    acumulado = (1 + rc).cumprod()
    return {
        "confianca_pct": confianca * 100,
        "var_diario_pct": -corte * 100,
        "cvar_diario_pct": -rc[rc <= corte].mean() * 100,
        "volatilidade_anual_pct": rc.std() * np.sqrt(252) * 100,
        "drawdown_maximo_pct": (acumulado / acumulado.cummax() - 1).min() * 100,
        "retorno_periodo_pct": (acumulado.iloc[-1] - 1) * 100,
    }


def grafico_distribuicao_risco(rc: pd.Series, risco: dict) -> io.BytesIO:
    """Histograma dos retornos diários da carteira com as linhas do VaR e do CVaR."""
    r = rc * 100
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    corte = -risco["var_diario_pct"]
    _, bordas, barras = ax.hist(r, bins=50, color="#2a78d6", edgecolor="white", linewidth=0.6)
    for barra, esquerda in zip(barras, bordas[:-1]):
        if esquerda < corte:
            barra.set_color("#e34948")
    ax.axvline(corte, color="#e34948", linewidth=2, linestyle="--",
               label=f"VaR {pct(risco['confianca_pct'], 0)}: {pct(-risco['var_diario_pct'])}")
    ax.axvline(-risco["cvar_diario_pct"], color="#8b1d1d", linewidth=2, linestyle=":",
               label=f"CVaR: {pct(-risco['cvar_diario_pct'])}")
    ax.set_xlabel("Retorno diário da carteira (%)", fontsize=11)
    ax.set_ylabel("Número de dias", fontsize=11)
    ax.set_title("Distribuição dos retornos diários e perdas extremas", fontsize=14)
    ax.legend(fontsize=10, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    return _png(fig)


def grafico_drawdown_carteira(rc: pd.Series) -> io.BytesIO:
    """Queda da carteira a partir do topo anterior (drawdown), dia a dia."""
    acumulado = (1 + rc).cumprod()
    dd = (acumulado / acumulado.cummax() - 1) * 100
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.fill_between(dd.index, dd.values, 0, color="#e34948", alpha=0.35, linewidth=0)
    ax.plot(dd.index, dd.values, color="#e34948", linewidth=1.4)
    minimo = dd.idxmin()
    ax.annotate(f"Pior queda: {pct(dd.min())}\n{minimo:%d/%m/%Y}", (minimo, dd.min()), textcoords="offset points",
                xytext=(10, -4), fontsize=9.5, va="top")
    ax.set_ylabel("% abaixo do topo", fontsize=11)
    ax.set_title("Queda da carteira a partir do topo anterior (drawdown)", fontsize=14)
    ax.margins(y=0.2)
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    return _png(fig)


def figuras_risco(pdf: "_Relatorio", rc: Optional[pd.Series], risco: Optional[dict]):
    """Os dois gráficos de risco, com legendas, logo após a tabela de VaR/CVaR."""
    if rc is None or not risco:
        return
    pdf.figura_com_legenda(
        grafico_distribuicao_risco(rc, risco), "Distribuição dos retornos diários",
        f"Cada barra conta quantos dias a carteira teve aquele retorno. As barras vermelhas são os "
        f"{pct(100 - risco['confianca_pct'], 0)} piores dias: a linha tracejada é o VaR (perda que só é superada "
        "nesses dias) e a pontilhada, o CVaR (perda média quando o VaR é superado).", altura_mm=85)
    pdf.figura_com_legenda(
        grafico_drawdown_carteira(rc), "Queda a partir do topo anterior",
        "Distância do valor da carteira para o maior valor já atingido no período, com os pesos atuais. Mostra o "
        "tamanho das perdas acumuladas e quanto tempo a carteira levou para se recuperar.", altura_mm=75)


def _png(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def grafico_alocacao(alocacao: pd.DataFrame) -> io.BytesIO:
    dados = alocacao[alocacao["Valor Investido (R$)"] > 0]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    fatias, _, autotextos = ax.pie(
        dados["Valor Investido (R$)"], labels=None, autopct="%1.1f%%", startangle=90, pctdistance=0.78,
        colors=CORES[:len(dados)], wedgeprops=dict(width=0.45, edgecolor="white"))
    for t in autotextos:
        t.set_fontsize(11)
        t.set_color("white")
    ax.legend(fatias, [f"{a}  ({brl(v)})" for a, v in zip(dados["Ativo"], dados["Valor Investido (R$)"])],
              loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=11, frameon=False)
    ax.set_title("Alocação do patrimônio por ativo", fontsize=14)
    return _png(fig)


def grafico_desempenho(historico: pd.DataFrame) -> io.BytesIO:
    base = historico / historico.iloc[0] * 100
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for i, col in enumerate(base.columns):
        estilo = dict(color="black", linewidth=2.6, linestyle="--") if col == "IBOVESPA" else \
            dict(color=CORES[i % len(CORES)], linewidth=1.8)
        ax.plot(base.index, base[col], label=col, **estilo)
    ax.axhline(100, color="grey", linewidth=0.8)
    ax.set_ylabel("Base 100", fontsize=11)
    ax.set_title("Rentabilidade acumulada em 1 ano (base 100) contra o Ibovespa", fontsize=14)
    ax.legend(fontsize=10, ncol=3, frameon=False)
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    return _png(fig)


def grafico_ke(tabela_capm: pd.DataFrame) -> io.BytesIO:
    ativos = list(tabela_capm["Ativo"])
    x = np.arange(len(ativos))
    largura = 0.38
    capm = tabela_capm["Ke CAPM (R$ %)"].values
    risco = tabela_capm["Ke CAPM + Risco-País (R$ %)"].values
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    b1 = ax.bar(x - largura / 2, capm, largura, label="CAPM", color=CORES[0])
    b2 = ax.bar(x + largura / 2, risco, largura, label="CAPM + Risco-País", color=CORES[3])
    for barras in (b1, b2):
        ax.bar_label(barras, labels=[num(v, 1) for v in barras.datavalues], fontsize=10, padding=2)
    ax.set_xticks(x, ativos, fontsize=11)
    ax.set_ylabel("Ke (R$ % a.a.)", fontsize=11)
    ax.set_ylim(0, max(risco) * 1.18)
    ax.set_title("Custo de capital próprio por ativo", fontsize=14)
    ax.legend(fontsize=11, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    ax.grid(axis="y", alpha=0.3)
    return _png(fig)


def grafico_sml(tabela_capm: pd.DataFrame, sml: pd.DataFrame) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for modelo, cor, marcador, col in [("CAPM", CORES[0], "o", "Ke CAPM (R$ %)"),
                                       ("CAPM + Risco-País", CORES[3], "D", "Ke CAPM + Risco-País (R$ %)")]:
        reta = sml[sml["Modelo"] == modelo]
        ax.plot(reta["Beta"], reta["Ke (R$ % a.a.)"], color=cor, linewidth=2.4, label=f"Reta {modelo}")
        pontos = tabela_capm[tabela_capm["Ativo"] != "CARTEIRA"].sort_values("Beta")
        ax.scatter(pontos["Beta"], pontos[col], color=cor, marker=marcador, s=55, zorder=3)
        # Reta vermelha (acima): rótulos acima; reta azul: abaixo. Betas vizinhos alternam esquerda/direita.
        acima = modelo != "CAPM"
        for i, (_, linha) in enumerate(pontos.iterrows()):
            esquerda = i % 2 == 0
            ax.annotate(linha["Ativo"], (linha["Beta"], linha[col]), textcoords="offset points",
                        xytext=(-5 if esquerda else 5, 8 if acima else -14), ha="right" if esquerda else "left",
                        fontsize=9, color=cor)
    ax.axvline(1.0, color="grey", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Beta (risco sistemático em relação ao Ibovespa)", fontsize=11)
    ax.set_ylabel("Ke (R$ % a.a.)", fontsize=11)
    ax.set_title("Reta do Mercado de Títulos (SML) e posição dos ativos", fontsize=14)
    ax.legend(fontsize=11, frameon=False)
    ax.grid(alpha=0.3)
    return _png(fig)


def carteira_no_plano(historico: pd.DataFrame, pesos: dict, rf_pct: float) -> Optional[dict]:
    """Retorno e volatilidade anualizados da carteira simulada (mesma métrica do otimizador)."""
    colunas = [a for a in pesos if a in historico.columns and pesos[a] > 0]
    if not colunas:
        return None
    w = pd.Series({a: pesos[a] for a in colunas}, dtype=float)
    w = w / w.sum()
    r = historico[colunas].pct_change(fill_method=None).dropna()
    if len(r) < 30:
        return None
    retorno = float((r.mean() * 252) @ w) * 100
    vol = float(np.sqrt(w @ (r.cov() * 252) @ w)) * 100
    return {"retorno": retorno, "volatilidade": vol, "sharpe": (retorno - rf_pct) / vol if vol > 0 else 0.0,
            "pesos": {a: float(100 * w[a]) for a in colunas}}


def grafico_markowitz(fronteira: dict, atual: Optional[dict], rotulo_atual: str = "Carteira simulada") -> io.BytesIO:
    sim = fronteira["simulacao_df"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    pontos = ax.scatter(sim["Volatilidade / Risco (%)"], sim["Retorno Esperado (%)"], c=sim["Índice Sharpe"],
                        cmap="viridis", s=9, alpha=0.75)
    barra = fig.colorbar(pontos, ax=ax)
    barra.set_label("Índice de Sharpe", fontsize=10)
    ms, mv = fronteira["max_sharpe"], fronteira["min_vol"]
    ax.scatter(ms["volatilidade"], ms["retorno"], marker="*", s=380, color="red", edgecolor="black",
               zorder=4, label="Máximo Sharpe")
    ax.scatter(mv["volatilidade"], mv["retorno"], marker="o", s=150, color="lime", edgecolor="black",
               zorder=4, label="Mínima volatilidade")
    if atual:
        ax.scatter(atual["volatilidade"], atual["retorno"], marker="X", s=190, color="orange", edgecolor="black",
                   zorder=5, label=rotulo_atual)
    ax.set_xlabel("Volatilidade / risco (% a.a.)", fontsize=11)
    ax.set_ylabel("Retorno esperado (% a.a.)", fontsize=11)
    ax.set_title("Fronteira eficiente de Markowitz (simulação Monte Carlo)", fontsize=14)
    ax.legend(fontsize=10, frameon=True, loc="lower right")
    ax.grid(alpha=0.3)
    return _png(fig)


class _Relatorio(FPDF):
    def __init__(self, data_texto: str, titulo: str = "Relatório de Simulação de Carteira", rodape: str = AVISO):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.data_texto = data_texto
        self.titulo = titulo
        self.rodape = rodape
        # As três variantes precisam existir (a itálica vem no pacote fonts-dejavu-extra); senão usa Helvetica
        self.unicode = all(os.path.exists(os.path.join(PASTA_FONTES, f))
                           for f in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf"))
        if self.unicode:
            self.add_font("DejaVu", "", os.path.join(PASTA_FONTES, "DejaVuSans.ttf"))
            self.add_font("DejaVu", "B", os.path.join(PASTA_FONTES, "DejaVuSans-Bold.ttf"))
            self.add_font("DejaVu", "I", os.path.join(PASTA_FONTES, "DejaVuSans-Oblique.ttf"))
            self.fonte = "DejaVu"
        else:
            self.fonte = "Helvetica"
        self.set_auto_page_break(auto=True, margin=18)
        self.set_margins(16, 16, 16)
        self.figura = 0
        self.tabela_n = 0

    def t(self, texto: str) -> str:
        """Sem a fonte DejaVu, troca símbolos fora do Latin-1."""
        if self.unicode:
            return texto
        return (texto.replace("β", "beta").replace("×", "x").replace("−", "-").replace("–", "-")
                .encode("latin-1", "replace").decode("latin-1"))

    def header(self):
        if self.page_no() == 1:
            return
        self.set_font(self.fonte, "I", 8)
        self.set_text_color(110)
        self.cell(0, 6, self.t(f"{self.titulo} · {self.data_texto}"), align="R")
        self.ln(8)
        self.set_text_color(0)

    def footer(self):
        self.set_y(-13)
        self.set_font(self.fonte, "I", 7.5)
        self.set_text_color(110)
        self.multi_cell(0, 3.6, self.t(f"{self.rodape}   Página {self.page_no()}"), align="C")
        self.set_text_color(0)

    def titulo_secao(self, texto: str, espaco_mm: float = 0):
        """`espaco_mm`: altura do conteúdo que deve ficar na mesma página do título."""
        if self.get_y() > 245 or self.get_y() + 16 + espaco_mm > self.h - 18:
            self.add_page()
        self.ln(3)
        self.set_font(self.fonte, "B", 14)
        self.set_text_color(25, 60, 120)
        self.cell(0, 9, self.t(texto), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(25, 60, 120)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.set_text_color(0)
        self.ln(3)

    def paragrafo(self, texto: str, tamanho: float = 10.5):
        self.set_font(self.fonte, "", tamanho)
        self.multi_cell(0, 5.4, self.t(texto), new_x="LMARGIN", new_y="NEXT")
        self.ln(1.5)

    def legenda(self, prefixo: str, texto: str):
        self.set_font(self.fonte, "B", 9)
        self.set_text_color(60)
        largura = self.get_string_width(self.t(prefixo)) + 1.5
        y = self.get_y()
        self.cell(largura, 4.8, self.t(prefixo))
        self.set_font(self.fonte, "I", 9)
        self.set_xy(self.l_margin + largura, y)
        self.multi_cell(0, 4.8, self.t(texto), new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)
        self.ln(4)

    def figura_com_legenda(self, imagem: io.BytesIO, titulo: str, explicacao: str, altura_mm: float = 92):
        if self.get_y() + altura_mm + 28 > self.h - 18:
            self.add_page()
        self.figura += 1
        self.image(imagem, x=self.l_margin, w=self.w - self.l_margin - self.r_margin, h=altura_mm,
                   keep_aspect_ratio=True)
        self.ln(1)
        self.legenda(f"Figura {self.figura} – {titulo}.", explicacao)

    def tabela(self, titulo: str, cabecalho: list, linhas: list, larguras: Optional[tuple] = None,
               fonte_dados: str = ""):
        if self.get_y() + 12 + 7 * (len(linhas) + 1) > self.h - 18:
            self.add_page()
        self.tabela_n += 1
        self.set_font(self.fonte, "B", 9)
        self.set_text_color(60)
        self.cell(0, 5, self.t(f"Tabela {self.tabela_n} – {titulo}"), new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)
        self.set_font(self.fonte, "", 9)
        self.set_draw_color(190)
        with self.table(col_widths=larguras, text_align="CENTER", line_height=6.2,
                        headings_style=_estilo_cabecalho(self.fonte)) as tab:
            linha = tab.row()
            for c in cabecalho:
                linha.cell(self.t(c))
            for valores in linhas:
                linha = tab.row()
                for v in valores:
                    linha.cell(self.t(str(v)))
        if fonte_dados:
            self.set_font(self.fonte, "I", 8)
            self.set_text_color(110)
            self.cell(0, 5, self.t(f"Fonte: {fonte_dados}"), new_x="LMARGIN", new_y="NEXT")
            self.set_text_color(0)
        self.ln(3)


def _estilo_cabecalho(fonte: str):
    from fpdf.fonts import FontFace
    return FontFace(family=fonte, emphasis="BOLD", color=255, fill_color=(25, 60, 120))


def secao_capm(pdf: "_Relatorio", numero: str, tabela_capm: pd.DataFrame, premissas: dict,
               sml: Optional[pd.DataFrame] = None):
    """Seção do CAPM e CAPM com risco-país: fórmulas, premissas, Ke por ativo e SML."""
    pdf.titulo_secao(f"{numero}. Custo de capital próprio: CAPM e CAPM com risco-país")
    pdf.paragrafo(
        "O custo de capital próprio (Ke) é o retorno mínimo que o acionista deve exigir para compensar o "
        "risco do ativo. Seguindo Assaf Neto, Lima e Araújo (2008) e Damodaran, os parâmetros vêm de uma "
        "economia estável (EUA) e o risco do Brasil entra pelo EMBI+:")
    pdf.set_font(pdf.fonte, "B", 10.5)
    pdf.multi_cell(0, 6, pdf.t("CAPM:  Ke = Rf + β × (Rm − Rf)\n"
                               "CAPM com risco-país:  Ke = Rf + β × (Rm − Rf) + Risco-País\n"
                               "Conversão para reais:  Ke(R$) = (1 + Ke(US$)) × (1 + inflação BR) / "
                               "(1 + inflação EUA) − 1"),
                   new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(2)
    pdf.paragrafo(
        "A Selic não é usada como taxa livre de risco porque já embute o risco Brasil; somar o EMBI+ a ela "
        "contaria o mesmo risco duas vezes (dupla contagem). O beta de cada ativo foi estimado pela regressão "
        "dos retornos diários de 1 ano contra o Ibovespa.", 9.5)
    pdf.tabela("Premissas do modelo", ["Premissa", "Valor"],
               [["Rf, T-Note 10 anos (EUA)", pct(premissas["rf_us_pct"]) + " a.a."],
                ["Prêmio de mercado (Rm − Rf)", pct(premissas["premio_mercado_pct"]) + " a.a."],
                ["Risco-país (EMBI+ Brasil)", pct(premissas["risco_pais_pct"]) + " a.a."],
                ["Inflação esperada Brasil", pct(premissas["inflacao_br_pct"]) + " a.a."],
                ["Inflação esperada EUA", pct(premissas["inflacao_us_pct"]) + " a.a."]],
               larguras=(110, 68),
               fonte_dados=f"{premissas.get('fonte_rf', 'informado pelo usuário')}; "
                           f"{premissas.get('fonte_risco_pais', 'informado pelo usuário')}")
    pdf.tabela("Custo de capital próprio por ativo",
               ["Ativo", "Peso", "Beta", "Ke CAPM (R$)", "Ke CAPM + RP (R$)"],
               [[a, pct(p, 1), num(b), pct(k1), pct(k2)]
                for a, p, b, k1, k2 in zip(tabela_capm["Ativo"], tabela_capm["Peso (%)"], tabela_capm["Beta"],
                                           tabela_capm["Ke CAPM (R$ %)"],
                                           tabela_capm["Ke CAPM + Risco-País (R$ %)"])])
    pdf.figura_com_legenda(
        grafico_ke(tabela_capm), "Custo de capital próprio por ativo",
        "Barras azuis: Ke pelo CAPM. Barras vermelhas: Ke somando o risco-país. A diferença entre as duas "
        f"é o prêmio pelo risco Brasil ({pct(premissas['risco_pais_pct'])} a.a. antes da conversão). "
        "A última coluna é a carteira, média ponderada pelos pesos.")
    if sml is not None and not sml.empty:
        pdf.figura_com_legenda(
            grafico_sml(tabela_capm, sml), "Reta do Mercado de Títulos (SML)",
            "Cada reta mostra o retorno exigido para cada nível de beta. Ativos à direita da linha pontilhada "
            "(beta maior que 1) oscilam mais que o Ibovespa e exigem retorno maior; à esquerda, oscilam menos. "
            "A reta vermelha fica acima da azul pelo valor do risco-país.")


def secao_markowitz(pdf: "_Relatorio", numero: str, fronteira: dict, atual: Optional[dict],
                    rf_markowitz_pct: float = 10.5, rotulo_atual: str = "Carteira simulada"):
    """Seção da fronteira eficiente: texto, tabela de pesos (atual × ótimas) e gráfico."""
    pdf.titulo_secao(f"{numero}. Fronteira eficiente de Markowitz")
    pdf.paragrafo(
        "A Teoria Moderna do Portfólio (Markowitz, 1952) mostra que o risco de uma carteira depende não só "
        "do risco de cada ativo, mas da correlação entre eles. Foram simuladas "
        f"{num(len(fronteira['simulacao_df']), 0)} combinações de pesos com os mesmos ativos e 1 ano de "
        "retornos diários; a borda superior da nuvem é a fronteira eficiente: o maior retorno possível para "
        "cada nível de risco. As carteiras ótimas foram refinadas por otimização numérica (SLSQP).")
    ms, mv = fronteira["max_sharpe"], fronteira["min_vol"]
    ativos_f = list(ms["pesos"])
    linhas = [[a, pct(atual["pesos"].get(a, 0.0), 1) if atual else "-", pct(ms["pesos"][a], 1),
               pct(mv["pesos"][a], 1)] for a in ativos_f]
    linhas += [
        ["Retorno esperado (a.a.)", pct(atual["retorno"]) if atual else "-", pct(ms["retorno"]), pct(mv["retorno"])],
        ["Volatilidade (a.a.)", pct(atual["volatilidade"]) if atual else "-", pct(ms["volatilidade"]),
         pct(mv["volatilidade"])],
        ["Índice de Sharpe", num(atual["sharpe"]) if atual else "-", num(ms["sharpe"]), num(mv["sharpe"])],
    ]
    pdf.tabela(f"Pesos e desempenho: {rotulo_atual.lower()} × carteiras ótimas",
               ["Ativo / métrica", rotulo_atual, "Máximo Sharpe", "Mínima volatilidade"], linhas,
               larguras=(55, 41, 41, 41),
               fonte_dados=f"retornos de 1 ano (Yahoo Finance); taxa livre de risco de {pct(rf_markowitz_pct, 1)} "
                           "a.a. no Sharpe")
    explicacao = ("Cada ponto é uma carteira com pesos diferentes, colorida pelo Índice de Sharpe (retorno acima "
                  "da taxa livre de risco por unidade de risco; quanto mais amarelo, melhor). A estrela vermelha "
                  "é a carteira de máximo Sharpe e o círculo verde, a de menor risco.")
    if atual:
        explicacao += (f" O X laranja é a {rotulo_atual.lower()}: quanto mais abaixo e à direita da fronteira, mais "
                       "retorno ela deixa de obter para o risco que corre.")
    pdf.figura_com_legenda(grafico_markowitz(fronteira, atual, rotulo_atual), "Fronteira eficiente de Markowitz", explicacao)
    pdf.paragrafo(
        "Atenção: retornos esperados calculados com apenas 1 ano de histórico são instáveis e tendem a "
        "concentrar os pesos nos ativos que mais subiram no período. Use as carteiras ótimas como referência "
        "de diversificação, não como previsão.", 9.5)


def gerar_relatorio_pdf(sim: dict, tabela_capm: pd.DataFrame, premissas: dict, sml: Optional[pd.DataFrame] = None,
                        momento: Optional[datetime] = None, fronteira: Optional[dict] = None,
                        rf_markowitz_pct: float = 10.5) -> bytes:
    """Monta o PDF completo e devolve os bytes.

    `fronteira`: resultado de OtimizadorMarkowitz.calcular_fronteira_eficiente (opcional)."""
    momento = momento or datetime.now()
    data_texto = momento.strftime("%d/%m/%Y %H:%M")
    alocacao = sim["alocacao"]
    historico = sim["historico"]
    total = float(alocacao["Valor Investido (R$)"].sum())
    sobra = float(sim["valor"]) - total
    pesos_valor = dict(zip(alocacao["Ativo"], alocacao["Valor Investido (R$)"]))
    risco = metricas_risco(historico, pesos_valor) if not historico.empty else None
    tem_capm = tabela_capm is not None and not tabela_capm.empty
    cart = tabela_capm[tabela_capm["Ativo"] == "CARTEIRA"].iloc[0] if tem_capm else None

    pdf = _Relatorio(data_texto)
    pdf.add_page()

    # Capa / resumo
    pdf.set_font(pdf.fonte, "B", 20)
    pdf.set_text_color(25, 60, 120)
    pdf.multi_cell(0, 10, pdf.t("Relatório de Simulação de Carteira"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(90)
    pdf.set_font(pdf.fonte, "", 10)
    pdf.cell(0, 6, pdf.t(f"Gerado em {data_texto} · Plataforma de Automação Financeira"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)
    pdf.ln(4)

    pdf.titulo_secao("1. Resumo")
    resumo = [
        ["Valor a investir", brl(sim["valor"])],
        ["Valor efetivamente investido", brl(total)],
        ["Sobra em caixa", brl(sobra)],
        ["Número de ativos", str(len(alocacao))],
        ["Compra fracionária", "Sim" if sim.get("fracionario") else "Não (apenas ações inteiras)"],
    ]
    if cart is not None:
        resumo += [["Beta da carteira", num(cart["Beta"])],
                   ["Ke pelo CAPM (R$)", pct(cart["Ke CAPM (R$ %)"]) + " a.a."],
                   ["Ke pelo CAPM com risco-país (R$)", pct(cart["Ke CAPM + Risco-País (R$ %)"]) + " a.a."]]
    if risco:
        resumo += [[f"VaR histórico diário ({pct(risco['confianca_pct'], 0)})", pct(risco["var_diario_pct"])],
                   ["Retorno da carteira em 1 ano", pct(risco["retorno_periodo_pct"])]]
    pdf.tabela("Principais números da simulação", ["Indicador", "Valor"], resumo, larguras=(110, 68))
    for aviso in sim.get("avisos", []):
        pdf.paragrafo(f"Observação: {aviso}", 9)

    # Composição
    pdf.titulo_secao("2. Composição da carteira")
    linhas = [[a, pct(p, 1), brl(pr), num(q, 2 if sim.get("fracionario") else 0), brl(v), pct(pe, 1)]
              for a, p, pr, q, v, pe in zip(alocacao["Ativo"], alocacao["Peso (%)"], alocacao["Preço (R$)"],
                                            alocacao["Quantidade"], alocacao["Valor Investido (R$)"],
                                            alocacao["Peso Efetivo (%)"])]
    pdf.tabela("Distribuição do valor entre os ativos",
               ["Ativo", "Peso-alvo", "Preço", "Quantidade", "Valor investido", "Peso efetivo"], linhas,
               fonte_dados="cotações de fechamento do Yahoo Finance")
    if total > 0:
        pdf.figura_com_legenda(
            grafico_alocacao(alocacao), "Alocação do patrimônio por ativo",
            "Cada fatia mostra a participação do ativo no valor efetivamente investido (peso efetivo). "
            "Diferenças em relação ao peso-alvo vêm do arredondamento para ações inteiras; o valor que não "
            "comprou uma ação inteira fica como sobra em caixa.", altura_mm=80)

    # Desempenho
    if not historico.empty:
        pdf.titulo_secao("3. Desempenho histórico (1 ano)")
        retornos = (historico.iloc[-1] / historico.iloc[0] - 1) * 100
        pdf.tabela("Retorno acumulado no período",
                   ["Ativo", "Retorno em 1 ano"], [[a, pct(r)] for a, r in retornos.items()], larguras=(90, 88),
                   fonte_dados=f"Yahoo Finance, {historico.index[0]:%d/%m/%Y} a {historico.index[-1]:%d/%m/%Y}")
        pdf.figura_com_legenda(
            grafico_desempenho(historico), "Rentabilidade acumulada em base 100",
            "Todos os ativos partem de 100 na data inicial; um valor de 120 significa alta de 20% no período. "
            "A linha preta tracejada é o Ibovespa, referência para avaliar se cada ativo superou o mercado. "
            "Preços ajustados por proventos.")

    # Risco
    if risco:
        pdf.titulo_secao("4. Risco de mercado da carteira")
        pdf.tabela("Métricas de risco calculadas com os retornos diários de 1 ano",
                   ["Métrica", "Valor"],
                   [[f"VaR histórico diário ({pct(risco['confianca_pct'], 0)})", pct(risco["var_diario_pct"])],
                    [f"CVaR / Expected Shortfall ({pct(risco['confianca_pct'], 0)})", pct(risco["cvar_diario_pct"])],
                    ["Volatilidade anualizada", pct(risco["volatilidade_anual_pct"])],
                    ["Queda máxima (drawdown)", pct(risco["drawdown_maximo_pct"])]],
                   larguras=(110, 68))
        pdf.paragrafo(
            f"Leitura: em um dia normal de mercado, com {pct(risco['confianca_pct'], 0)} de confiança, a perda da "
            f"carteira não deve passar de {pct(risco['var_diario_pct'])} (VaR), o que equivale a cerca de "
            f"{brl(total * risco['var_diario_pct'] / 100)} sobre o valor investido. Nos dias em que esse limite é "
            f"rompido, a perda média observada foi de {pct(risco['cvar_diario_pct'])} (CVaR). O VaR usa dados "
            "passados e vale para condições normais; deve ser complementado por testes de estresse.", 10)
        figuras_risco(pdf, retornos_carteira(historico, pesos_valor), risco)

    # CAPM
    if tem_capm:
        secao_capm(pdf, "5", tabela_capm, premissas, sml)

    # Markowitz
    if fronteira:
        atual = carteira_no_plano(historico, pesos_valor, rf_markowitz_pct) if not historico.empty else None
        secao_markowitz(pdf, "6", fronteira, atual, rf_markowitz_pct)

    # Metodologia
    pdf.titulo_secao("Metodologia e fontes")
    pdf.paragrafo(
        "Cotações: Yahoo Finance (fechamento ajustado, 1 ano). Beta: covariância dos retornos diários do ativo "
        "com o Ibovespa dividida pela variância do Ibovespa. Risco: VaR e CVaR históricos dos retornos diários da "
        "carteira ponderados pelo valor investido.", 9.5)
    pdf.paragrafo(
        "Referências: ASSAF NETO, A.; LIMA, F. G.; ARAÚJO, A. M. P. Uma proposta metodológica para o cálculo "
        "do custo de capital no Brasil. R.Adm., v. 43, n. 1, 2008. DAMODARAN, A. Investment Valuation, 2. ed., "
        "cap. 7 e 8, 2002. MARKOWITZ, H. Portfolio Selection, 1952.", 9.5)

    saida = pdf.output()
    return bytes(saida)

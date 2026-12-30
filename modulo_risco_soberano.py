"""Risco-país (EMBI+ Brasil) pela série pública do IPEADATA, em % a.a.

A série termina em jul/2024, quando o JP Morgan encerrou a distribuição gratuita; usa a última leitura.
"""

from __future__ import annotations

import json
import urllib.request

import pandas as pd

URL_EMBI = "http://www.ipeadata.gov.br/api/odata4/ValoresSerie(SERCODIGO='JPM366_EMBI366')"
EMBI_PADRAO_PONTOS = 200.0
CABECALHO = {"User-Agent": "Mozilla/5.0 (PlataformaAutomacaoFinanceira)"}


def _baixar(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=CABECALHO)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def ler_embi_ipeadata(conteudo: bytes) -> pd.DataFrame:
    """JSON do IPEADATA -> DataFrame diário (data, embi_pontos), sem valores vazios."""
    valores = json.loads(conteudo.decode("utf-8")).get("value", [])
    df = pd.DataFrame(valores)
    if df.empty:
        return pd.DataFrame(columns=["data", "embi_pontos"])
    df = df.rename(columns={"VALDATA": "data", "VALVALOR": "embi_pontos"})
    df["data"] = pd.to_datetime(df["data"].str[:10])
    df["embi_pontos"] = pd.to_numeric(df["embi_pontos"], errors="coerce")
    return df[["data", "embi_pontos"]].dropna().sort_values("data").reset_index(drop=True)


def ultimo_embi(embi_diario: pd.DataFrame) -> tuple:
    """(pontos, data) da última leitura disponível; (padrão, None) se a série estiver vazia."""
    if embi_diario.empty:
        return EMBI_PADRAO_PONTOS, None
    linha = embi_diario.iloc[-1]
    return float(linha["embi_pontos"]), linha["data"]


def baixar_embi() -> pd.DataFrame:
    return ler_embi_ipeadata(_baixar(URL_EMBI, timeout=90))


def risco_pais_atual_pct() -> tuple:
    """(risco-país em % a.a., descrição da fonte). Usa 2,00% se a série não puder ser obtida."""
    try:
        pontos, data = ultimo_embi(baixar_embi())
        if data is not None:
            return round(pontos / 100, 2), f"EMBI+ Brasil (IPEADATA, última leitura em {data:%d/%m/%Y})"
    except Exception:
        pass
    return EMBI_PADRAO_PONTOS / 100, "valor padrão (EMBI+ indisponível)"

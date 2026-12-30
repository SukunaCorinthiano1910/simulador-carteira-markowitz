"""Converte o que o usuário digita no símbolo do Yahoo Finance.

Exemplos: "petr4" -> PETR4.SA; "BBSE" -> BBSE3.SA (classe mais negociada); "ITUB" -> ITUB4.SA;
"MANU" -> MANU (NYSE); "AAPL" -> AAPL; "Manchester United" -> MANU; "^BVSP" -> ^BVSP.

Ordem: (1) formas diretas do ticker, testando se há cotações; (2) para 4 letras sem número, as
classes da B3 (3, 4, 11, 5, 6), escolhendo a de maior volume financeiro; (3) o próprio texto como
ticker estrangeiro; (4) a busca do Yahoo Finance por ticker ou nome da empresa.

Status Invest e Google Finance não são usados: o primeiro bloqueia acessos automáticos com
verificação anti-robô e o segundo monta os dados da página por JavaScript.
"""
from __future__ import annotations

import logging
import re
import unicodedata
import warnings
from functools import lru_cache

CLASSES_B3 = ("3", "4", "11", "5", "6")
RE_B3_COMPLETO = re.compile(r"^[A-Z]{4}\d{1,2}$")
RE_BASE_B3 = re.compile(r"^[A-Z]{4}$")
RE_FRACIONARIO = re.compile(r"\d+[FQ]\.SA$")   # mercado fracionário / lotes especiais
BOLSAS_PREFERIDAS = ("SAO", "NYQ", "NMS", "NGM", "NCM", "ASE", "PCX", "BTS")
TIPOS_ACEITOS = {"EQUITY", "ETF", "INDEX"}

SIMBOLOS_MOEDA = {"BRL": "R$", "USD": "US$", "EUR": "€", "GBP": "£", "GBp": "GBp", "JPY": "¥"}


class TickerNaoEncontrado(ValueError):
    pass


def _volumes_financeiros(simbolos: list) -> dict:
    """Média de preço × volume no último mês de cada símbolo, numa única consulta.
    Símbolos sem cotação ficam de fora do resultado."""
    import yfinance as yf

    log = logging.getLogger("yfinance")
    nivel = log.level
    log.setLevel(logging.CRITICAL)  # tickers inexistentes geram avisos esperados
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dados = yf.download(list(simbolos), period="1mo", auto_adjust=True, progress=False, threads=True)
    except Exception:
        return {}
    finally:
        log.setLevel(nivel)
    if dados is None or dados.empty:
        return {}
    fech, vol = dados["Close"], dados["Volume"]
    if not hasattr(fech, "columns"):          # um único símbolo
        fech, vol = fech.to_frame(simbolos[0]), vol.to_frame(simbolos[0])
    resultado = {}
    for s in simbolos:
        if s in fech.columns and fech[s].notna().any():
            resultado[s] = float((fech[s] * vol[s]).fillna(0).mean())
    return resultado


def _normalizar(texto: str) -> str:
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Z0-9 ]", " ", sem_acento.upper())


def _buscar_yahoo(texto: str) -> list:
    import yfinance as yf
    try:
        return yf.Search(texto, max_results=10, news_count=0).quotes or []
    except Exception:
        return []


def _candidatos_diretos(texto: str) -> list:
    if texto.startswith("^") or any(c in texto for c in ".-="):
        return [texto]
    if RE_B3_COMPLETO.match(texto):
        return [f"{texto}.SA", texto]
    return []


def _corresponde(q: dict, texto: str) -> bool:
    """O resultado da busca precisa bater com o digitado: pelo ticker ou por todas as palavras do nome."""
    base = q["symbol"].upper().split(".")[0]
    if base.startswith(texto.replace(" ", "")):
        return True
    nome = _normalizar(f"{q.get('shortname') or ''} {q.get('longname') or ''}")
    palavras = [p for p in _normalizar(texto).split() if len(p) >= 2]
    return bool(palavras) and all(re.search(rf"\b{p}", nome) for p in palavras)


def _escolher_da_busca(cotacoes: list, texto: str) -> str | None:
    validas = [
        q for q in cotacoes
        if q.get("symbol") and (q.get("quoteType") or "").upper() in TIPOS_ACEITOS
        and not RE_FRACIONARIO.search(q["symbol"]) and _corresponde(q, texto)
    ]
    if not validas:
        return None
    # Bolsas preferidas (B3 e EUA) primeiro; depois a ordem de relevância do Yahoo
    validas.sort(key=lambda q: BOLSAS_PREFERIDAS.index(q.get("exchange"))
                 if q.get("exchange") in BOLSAS_PREFERIDAS else len(BOLSAS_PREFERIDAS))
    com_cotacao = _volumes_financeiros([q["symbol"] for q in validas])
    for q in validas:
        if q["symbol"] in com_cotacao:
            return q["symbol"]
    return None


@lru_cache(maxsize=256)
def resolver_ticker(entrada: str) -> dict:
    """Retorna {'simbolo', 'exibicao', 'origem', 'alternativas'} ou levanta TickerNaoEncontrado."""
    texto = " ".join((entrada or "").split()).upper()
    if not texto:
        raise TickerNaoEncontrado("Informe um ticker ou o nome da empresa.")
    sem_espaco = " " not in texto

    if sem_espaco:
        diretos = _candidatos_diretos(texto)
        if diretos:
            existentes = _volumes_financeiros(diretos)
            for simbolo in diretos:
                if simbolo in existentes:
                    return _resultado(simbolo, "ticker informado")
        else:
            # Classes da B3 (para 4 letras) e o próprio texto como ticker estrangeiro, numa só consulta
            classes = [f"{texto}{c}.SA" for c in CLASSES_B3] if RE_BASE_B3.match(texto) else []
            existentes = _volumes_financeiros(classes + [texto])
            na_b3 = {s: v for s, v in existentes.items() if s in classes}
            if na_b3:
                ordem = sorted(na_b3, key=na_b3.get, reverse=True)
                alternativas = ordem[1:] + ([texto] if texto in existentes else [])
                return _resultado(ordem[0], "classe mais negociada na B3", alternativas)
            if texto in existentes:
                return _resultado(texto, "ticker estrangeiro")

    simbolo = _escolher_da_busca(_buscar_yahoo(texto), texto)
    if simbolo:
        return _resultado(simbolo, "busca do Yahoo Finance")
    raise TickerNaoEncontrado(
        f"Não encontrei '{entrada.strip()}' na B3 nem em bolsas estrangeiras. Confira o código "
        "(ex.: BBSE3, PETR4, AAPL) ou digite o nome da empresa.")


def _resultado(simbolo: str, origem: str, alternativas: list | None = None) -> dict:
    return {
        "simbolo": simbolo,
        "exibicao": simbolo[:-3] if simbolo.endswith(".SA") else simbolo,
        "origem": origem,
        "alternativas": [a[:-3] if a.endswith(".SA") else a for a in (alternativas or [])],
    }


def simbolo_moeda(codigo: str | None) -> str:
    """'BRL' -> 'R$', 'USD' -> 'US$'; códigos desconhecidos voltam como estão (ou R$ se vazio)."""
    if not codigo:
        return "R$"
    return SIMBOLOS_MOEDA.get(codigo, codigo)

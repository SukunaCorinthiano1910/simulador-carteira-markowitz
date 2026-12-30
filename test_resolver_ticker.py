"""Testes do resolver_ticker sem internet: as consultas ao Yahoo são simuladas."""
import pytest

import resolver_ticker as rt

# Volume financeiro médio simulado por símbolo (ausente = sem cotação)
MERCADO = {
    "BBSE3.SA": 2.0e8,
    "ITUB3.SA": 1.0e8, "ITUB4.SA": 9.0e8, "ITUB": 5.0e8,
    "KLBN3.SA": 1.0e6, "KLBN4.SA": 2.0e7, "KLBN11.SA": 1.5e8,
    "PETR4.SA": 2.0e9,
    "MANU": 3.0e7, "AAPL": 9.0e9,
    "^BVSP": 1.0,
}
BUSCA = {
    "BB SEGURIDADE": [
        {"symbol": "BBSE3.SA", "exchange": "SAO", "quoteType": "EQUITY", "shortname": "BBSEGURIDADEON NM",
         "longname": "BB Seguridade Participações S.A."},
        {"symbol": "BBSEY", "exchange": "PNK", "quoteType": "EQUITY", "shortname": "BB Seguridade Participacoes SA"},
    ],
    "MANCHESTER UNITED": [
        {"symbol": "MUF.F", "exchange": "FRA", "quoteType": "EQUITY", "shortname": "Manchester United PLC"},
        {"symbol": "MANU", "exchange": "NYQ", "quoteType": "EQUITY", "shortname": "Manchester",
         "longname": "Manchester United plc"},
    ],
    "XPTO": [
        {"symbol": "0P0001SE6Y.SA", "exchange": "SAO", "quoteType": "MUTUALFUND", "shortname": "Fundo Qualquer"},
        {"symbol": "XYZ3.SA", "exchange": "SAO", "quoteType": "EQUITY", "shortname": "Outra Empresa"},
    ],
}


@pytest.fixture(autouse=True)
def mercado_simulado(monkeypatch):
    rt.resolver_ticker.cache_clear()
    consultas = []

    def volumes(simbolos):
        consultas.append(list(simbolos))
        return {s: MERCADO[s] for s in simbolos if s in MERCADO}

    monkeypatch.setattr(rt, "_volumes_financeiros", volumes)
    monkeypatch.setattr(rt, "_buscar_yahoo", lambda texto: BUSCA.get(texto, []))
    yield consultas
    rt.resolver_ticker.cache_clear()


@pytest.mark.parametrize("entrada, esperado, origem", [
    ("BBSE", "BBSE3", "classe mais negociada na B3"),
    (" bbse ", "BBSE3", "classe mais negociada na B3"),
    ("ITUB", "ITUB4", "classe mais negociada na B3"),
    ("KLBN", "KLBN11", "classe mais negociada na B3"),
    ("petr4", "PETR4", "ticker informado"),
    ("PETR4.SA", "PETR4", "ticker informado"),
    ("^BVSP", "^BVSP", "ticker informado"),
    ("MANU", "MANU", "ticker estrangeiro"),
    ("aapl", "AAPL", "ticker estrangeiro"),
    ("BB Seguridade", "BBSE3", "busca do Yahoo Finance"),
    ("Manchester United", "MANU", "busca do Yahoo Finance"),
])
def test_resolve_exemplos(entrada, esperado, origem):
    r = rt.resolver_ticker(entrada)
    assert r["exibicao"] == esperado
    assert r["origem"] == origem


def test_alternativas_incluem_outras_classes_e_adr():
    r = rt.resolver_ticker("ITUB")
    assert r["simbolo"] == "ITUB4.SA"
    assert r["alternativas"] == ["ITUB3", "ITUB"]


def test_base_b3_faz_uma_unica_consulta(mercado_simulado):
    rt.resolver_ticker("KLBN")
    assert len(mercado_simulado) == 1
    assert set(mercado_simulado[0]) == {"KLBN3.SA", "KLBN4.SA", "KLBN11.SA", "KLBN5.SA", "KLBN6.SA", "KLBN"}


def test_busca_rejeita_resultado_sem_relacao():
    # Nem o fundo (tipo não aceito) nem a outra empresa (nome e ticker diferentes) servem
    with pytest.raises(rt.TickerNaoEncontrado):
        rt.resolver_ticker("XPTO")


def test_entrada_vazia():
    with pytest.raises(rt.TickerNaoEncontrado):
        rt.resolver_ticker("   ")


def test_erro_e_value_error_para_o_app():
    assert issubclass(rt.TickerNaoEncontrado, ValueError)


def test_simbolo_moeda():
    assert rt.simbolo_moeda("BRL") == "R$"
    assert rt.simbolo_moeda("USD") == "US$"
    assert rt.simbolo_moeda(None) == "R$"
    assert rt.simbolo_moeda("CHF") == "CHF"

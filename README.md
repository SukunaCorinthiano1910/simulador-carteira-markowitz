# Simulador de Carteira

App em [Streamlit](https://streamlit.io) que simula um investimento em até 5 ativos e aplica a teoria moderna do portfólio: Markowitz, CAPM com risco-país e VaR.

## O que ele faz

- **Alocação:** distribui o valor pelos pesos escolhidos, em ações inteiras ou frações.
- **Desempenho de 1 ano** contra o Ibovespa.
- **CAPM e CAPM com risco-país**, com a reta de mercado (SML).
- **Covariância, diversificação e Monte Carlo** da carteira.
- **Fronteira eficiente de Markowitz:** carteiras de máximo Sharpe e de mínima volatilidade.
- **VaR, CVaR e drawdown** com 95% ou 99% de confiança.
- **Relatório em PDF** com figuras numeradas e legendas.

## Como rodar

Precisa de Python 3.9 ou mais novo.

```bash
git clone https://github.com/SukunaCorinthiano1910/simulador-carteira-markowitz.git
cd simulador-carteira-markowitz
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

As cotações vêm do Yahoo Finance, então é preciso ter internet.

## Limitações

- A fronteira usa 1 ano de histórico e taxa livre de risco de 10,5% a.a.; mude o valor no código se precisar.
- Ativos estrangeiros entram na moeda de origem, sem conversão para reais.
- A otimização favorece o que mais subiu no período.
- É uma análise educacional, não uma recomendação de investimento.

## Estrutura

| Arquivo | Conteúdo |
|---|---|
| `app.py` | Ponto de entrada do Streamlit |
| `aba_simulador.py` | Tela |
| `paineis.py` | Painéis de CAPM e covariância |
| `modulo_carteira.py` | Alocação, beta, CAPM, decomposição do risco e Monte Carlo |
| `modulo_markowitz.py` | Fronteira eficiente e métricas de risco |
| `modulo_risco_soberano.py` | Risco-país (EMBI+) |
| `modulo_relatorio.py` | Relatório em PDF |
| `resolver_ticker.py` | Converte o texto digitado no símbolo do Yahoo Finance |
| `formatacao.py` | Números no padrão brasileiro (R$ 1.234,56) |
| `test_*.py` | Testes (sem internet) |
| `pagina.py` | Evita a tradução automática do navegador, que deixa textos desatualizados na tela |

## Contribuindo

Ideias, correções e melhorias são bem-vindas. Bons pontos de partida:

- mais de 5 ativos;
- conversão cambial de ativos estrangeiros.

Para contribuir:

1. Faça um *fork* e crie um branch para a sua mudança.
2. Rode os testes: `python -m pytest -q`.
3. Abra um *pull request* explicando o que mudou e por quê.

## Licença

[MIT](LICENSE): use, modifique e distribua à vontade, mantendo o aviso de autoria.

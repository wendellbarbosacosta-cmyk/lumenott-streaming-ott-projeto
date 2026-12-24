# LumenOTT Analytics — Governança de Streaming, QoE (Conviva), Monetização AVOD & Churn OTT

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.1%2B-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-0.13%2B-4C72B0?style=for-the-badge)](https://seaborn.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-5.18%2B-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![Standards](https://img.shields.io/badge/Conviva-CTA--5004%20%7C%20IAB%20SSAI-6366F1?style=for-the-badge)](#2-regras-de-negócio--kpis-principais-analisados)
[![PEP 8](https://img.shields.io/badge/PEP%208-Compliant-10B981?style=for-the-badge)](#auditoria-e-certificação-técnica)
[![Pytest](https://img.shields.io/badge/Pytest-10%2F10%20Passed-16A34A?style=for-the-badge&logo=pytest&logoColor=white)](tests/test_streaming_ott_analytics.py)
[![CI Pipeline](https://github.com/wendellbarbosacosta-cmyk/lumenott-streaming-ott-projeto/actions/workflows/ci.yml/badge.svg?style=for-the-badge)](https://github.com/wendellbarbosacosta-cmyk/lumenott-streaming-ott-projeto/actions/workflows/ci.yml)

> **Segmento:** Streaming, Mídia Digital & OTT (SVOD + AVOD + Live Sports) | **Padrões de Mercado:** Conviva State of Streaming • CTA-5004 QoE • IAB Tech Lab (SSAI/VAST)

---

## 1. Contexto do Problema de Negócio

Operações modernas de **Streaming & OTT híbrido (assinatura SVOD + camada publicitária AVOD + transmissão de Esportes Ao Vivo em 4K)** operam sob margens altamente sensíveis à qualidade técnica da entrega de vídeo (**QoE — Quality of Experience**). Em eventos de pico simultâneo (finais de campeonato, estreias de séries originais e canais FAST), uma arquitetura legada baseada em **Single-CDN + Client-Side Ad Insertion (CSAI)** desencadeia três efeitos financeiros em cascata:

1. **Churn de Assinantes SVOD (R$ 443,56M/ano)**: taxas de travamento (*Rebuffering Ratio*) acima de 1,50% derrubam a conclusão e elevam o churn em 30 dias para 11,9% (vs 3,3% na arquitetura moderna).
2. **Erosão de Receita Publicitária AVOD (R$ 206,28M/ano)**: latência de início de vídeo (*Video Startup Time — VST*) acima de 4,5 s gera abandono antes do primeiro frame (**EBVS — Exit Before Video Start**), somado a bloqueadores e timeouts de tags CSAI.
3. **Desperdício de Egress de CDN & Re-transcodificação (R$ 83,33M/ano)**: retries de segmentos HLS/DASH congestionados e ausência de *Per-Title Encoding* (AV1/HEVC) inflam o custo variável por gigabyte entregue.

Este projeto audita **500 coortes de conteúdo × plataforma (`LMN-8001` a `LMN-8500`, 28,16 milhões de MAU)** em Python (PEP 8) e entrega um diagnóstico executivo acionável para CTO, VP de Produto, Head de Monetização AVOD e CFO.

---

## 2. Regras de Negócio & KPIs Principais Analisados

| Regra / KPI | Referência de Mercado | Meta Elite / Saudável | Limiar de Ruptura Crítica | Baseline Auditado (500 Coortes) |
| :--- | :--- | :---: | :---: | :---: |
| **Regra 1 — Rebuffering Ratio (%)** | Conviva State of Streaming | <= 0,50% | > 1,50% (255 coortes) | **1,64%** |
| **Regra 2 — Video Startup Time (VST)** | CTA-5004 QoE | <= 2,00 s | > 4,50 s EBVS (193 coortes) | **3,50 s** |
| **Regra 3 — Ad-Fill AVOD & Churn 30d** | IAB Tech Lab SSAI | Ad-Fill >= 88% / Churn <= 4,5% | Ad-Fill < 70% ou Churn > 9,0% | **77,3%** / **7,78%** |
| **Cobertura Multi-CDN + Edge ABR + SSAI** | Arquitetura OTT 4.0 | >= 85,0% | < 50,0% | **47,8%** (239/500) |
| **Perda Evitável Anual (SVOD + AVOD + CDN)** | FinOps & Revenue Ops | Minimização Estrutural | 87,4% da perda total | **R$ 641,05M / ano** |

---

## 3. Storytelling Executivo — Respostas às 3 Perguntas Críticas de Negócio

### Q1. Onde está concentrado o vazamento financeiro de SVOD, AVOD e CDN? (Pareto)
- **Top 2 Verticais de Conteúdo** concentram **73,6% (R$ 471,76M)** de toda a perda evitável anual:
  1. **Esportes Ao Vivo (Futebol & PPV 4K):** R$ 328,53M (51,2%), com apenas 25,4% de cobertura Multi-CDN, Rebuffering de 2,38% e Churn 30d de 9,93%.
  2. **Séries Originais & Estreias SVOD:** R$ 143,23M (22,3%), com Rebuffering de 1,82% e VST de 3,75 s.
- **Top 2 Plataformas de Dispositivo** respondem por **64,2% (R$ 411,53M)** da perda evitável:
  1. **Smart TVs Legadas (Tizen/WebOS 2018–2021):** R$ 246,30M (38,4%), VST médio de 4,49 s e Ad-Fill de 70,9%.
  2. **Web Desktop & Mobile Browser (CSAI):** R$ 165,22M (25,8%), fortemente afetado por ad-blockers e timeouts client-side (Ad-Fill 74,7%).

![Pareto de Perda Evitável por Vertical OTT](outputs_lumenott/q1_pareto_verticais_ott.png)

### Q2. Qual a causalidade técnica da arquitetura Multi-CDN + Edge ABR + SSAI sobre QoE e prejuízo?
- Coortes com **Multi-CDN + Edge ABR + SSAI** (n = 239) registram **7,8× menos rebuffering** (0,36% vs 2,81%), **VST 3,5× mais rápido** (1,52 s vs 5,32 s), **Churn 30d 3,6× menor** (3,30% vs 11,88%) e **perda anual média 45,9× menor** (R$ 59,9 mil vs R$ 2,75M por coorte).
- O limiar **Rebuffering > 1,50%** multiplica o prejuízo médio por coorte em **46,7×** (R$ 2,79M vs R$ 59,8 mil na faixa QoE Elite).

Explorar mapa interativo de risco QoE (Plotly Dark + CDN): [q2_mapa_qoe_rebuffer_vst.html](outputs_lumenott/q2_mapa_qoe_rebuffer_vst.html)

### Q3. Qual o ROI e payback em 12 meses do Plano Streaming 4.0?
A combinação das **3 alavancas de engenharia e monetização** em **363 coortes elegíveis** (CAPEX anual de **R$ 39,00M** — Multi-CDN R$ 18,0M + SSAI R$ 11,5M + Per-Title AV1/Live Warmup R$ 9,5M) entrega:
- **Rebuffering Projetado:** 1,64% → **0,42%** (Meta Conviva OK <= 0,50%)
- **VST Projetado:** 3,50 s → **1,70 s** (Meta CTA-5004 OK <= 2,00 s)
- **Ad-Fill / Churn 30d:** 77,3% → **91,2%** | 7,78% → **4,31%**
- **Coortes em Ruptura Crítica (> 1,50%):** 255 → **0** (-100,0%)
- **Economia Bruta / Ganho Líquido 12M:** **R$ 542,16M** / **R$ 503,16M** (**ROI 13,90×** • **Payback 0,9 mês**)

Explorar Business Case interativo (Plotly Dark + CDN): [q3_waterfall_streaming_4_0.html](outputs_lumenott/q3_waterfall_streaming_4_0.html)

---

## 4. Principais Insights Visuais Obtidos

1. **Pareto por Vertical (`q1_pareto_verticais_ott.png`):** evidencia que priorizar *Esportes Ao Vivo* e *Séries Originais SVOD* endereça 73,6% de toda a erosão financeira anual.
2. **Mapa de Risco QoE (`q2_mapa_qoe_rebuffer_vst.html`):** separa visualmente o cluster **Conviva Elite (<= 0,50% e <= 2,0 s)** da nuvem crítica de **Single-CDN + CSAI** acima de 1,50% de rebuffering.
3. **Waterfall Streaming 4.0 (`q3_waterfall_streaming_4_0.html`):** traduz o CAPEX de R$ 39,0M em R$ 503,16M de ganho líquido no primeiro ano.

---

## 5. Como Executar Localmente

```bash
git clone https://github.com/wendellbarbosacosta-cmyk/lumenott-streaming-ott-projeto.git
cd lumenott-streaming-ott-projeto

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
# python -m venv .venv
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pytest -v
python pipeline_streaming_ott_analytics.py
```

**Artefatos gerados em `outputs_lumenott/`:**
- `q1_pareto_verticais_ott.png` (Seaborn 300 DPI)
- `q2_mapa_qoe_rebuffer_vst.html` (Plotly Dark interativo via CDN)
- `q3_waterfall_streaming_4_0.html` (Plotly Dark Waterfall interativo via CDN)

**Base calibrada preservada na raiz:**
- `dataset_streaming_ott_lumenott.csv` (500 coortes, 20 colunas, 0 nulos — nunca sobrescrita pelo pipeline)

---

## 6. Próximos Passos (Fase 2 — Evolução em Produção)

1. **Telemetria em Tempo Real (CMCD CTA-5004 + Kafka/Flink):** ingerir beacons de player a cada 10 s para failover automático entre CDNs por operadora/ASN antes do rebuffering cruzar 0,50%.
2. **Modelo Preditivo de Churn por QoE (XGBoost / Survival Analysis):** estimar risco individual de cancelamento em 14 dias após sessões degradadas e acionar retenção pró-ativa.
3. **Otimização Dinâmica de Ad-Pod & Header Bidding SSAI:** calibrar carga de anúncios por tolerância de audiência maximizando ARPU + eCPM sem elevar abandono.
4. **FinOps de Codificação Per-Title ML (AV1/HEVC):** adaptar escada de bitrates por complexidade de cena e popularidade, reduzindo egress de CDN em 25%–35% adicionais.

---

## Auditoria e Certificação Técnica

Auditoria técnica concluída em **24/12/2026** com as seguintes validações e melhorias aplicadas:
- **Parser booleano seguro (`parse_bool_flag`):** no CSV calibrado, `has_multi_cdn_ssai` é codificada como strings `"Sim"`/`"Nao"` — corrigido com `pd.api.types.is_numeric_dtype` e mapeamento explícito (`StringDtype`-safe no Pandas 3 / Python 3.14), eliminando falhas de `.mean()` e coerções incorretas de `bool("Nao") == True`.
- **Preservação do CSV calibrado:** implementada `load_or_generate_dataset()`, evitando sobrescrita ou duplicação da base auditável (`dataset_streaming_ott_lumenott.csv`, 500 coortes, 20 colunas, 0 nulos).
- **Vetorização completa (NumPy/Pandas):** removidos loops de geração (`build_streaming_dataset`) e `itertuples()` da simulação (`simulate_streaming_4_0`), mantendo paridade exata das 3 alavancas sequenciais.
- **Robustez visual e CLI:** backend headless `matplotlib.use("Agg")`, proteção UTF-8 no `stdout`, gráfico Pareto em 300 DPI com rótulos de valor e percentual, e 2 relatórios Plotly Dark leves via `include_plotlyjs="cdn"`.
- **Qualidade automatizada:** suíte com **10 testes unitários Pytest (10/10 aprovados)** cobrindo integridade de schema, identidades financeiras, parser booleano, classificadores de tier, Q1/Q2/Q3, determinismo e exportação visual, integrada ao **GitHub Actions CI**.

---

## Autor

**Wendell Barbosa Costa**  
Data Analyst  
GitHub: [@wendellbarbosacosta-cmyk](https://github.com/wendellbarbosacosta-cmyk)

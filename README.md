# Momento do SMOTE e vazamento na avaliação de modelos de falta em consultas

Código do experimento do artigo sobre como o momento de aplicação do SMOTE afeta a avaliação de modelos que preveem faltas em consultas médicas. Trabalho da disciplina Metodologia da Pesquisa Científica (UFF).

## Pergunta

Comparamos três cenários com regressão logística, árvore de decisão e Random Forest:

| Cenário | O que acontece |
|---|---|
| **A** | SMOTE aplicado antes da divisão treino/validação (vazamento) |
| **B** | SMOTE aplicado somente no treino |
| **C** | Sem SMOTE |

São dez divisões internas (sementes 42 a 51), avaliadas contra um teste final reservado de 9.895 consultas reais. A incerteza da diferença A − B no teste final é estimada por bootstrap pareado por grupos de registros (2.000 reamostragens).

## Dados

A base **não está neste repositório**. Baixe o arquivo `medical-appointments-no-show-en.csv` da fonte original:

> Salazar, L. H. (2023). *Medical Appointments No-Show*. Mendeley Data, versão 1. https://doi.org/10.17632/wm6w2fvkfj.1 (licença CC BY 4.0)

Ela tem 49.593 consultas de 2016 a 2022, do Centro Especializado em Reabilitação da Univali (SUS). O experimento usa todos os anos.

## Estrutura

```
notebooks/
  MPC_Experimento_SMOTE_todos_os_anos.ipynb        experimento executado localmente, com todas as saídas
  MPC_Experimento_SMOTE_todos_os_anos_COLAB.ipynb  mesmo experimento, para rodar no Google Colab
scripts/
  bootstrap_mpc_todos_os_anos.py   bootstrap da diferença A − B no teste final (IC95%)
  figura1.py                       gera a Figura 1 do artigo
```

As duas versões do notebook diferem apenas no carregamento dos dados. A local lê o CSV do disco e a do Colab abre a janela de upload. Nos notebooks, a variável se chama `dados_2019` por herança de uma versão anterior, mas contém todos os anos.

## Como reproduzir

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt jupyter
```

1. **Experimento.** Coloque o CSV na pasta `notebooks/` e execute `MPC_Experimento_SMOTE_todos_os_anos.ipynb`. Se preferir o Colab, use a versão `_COLAB` e envie o CSV quando a janela de upload aparecer. A última célula gera `resultados_mpc_todos_os_anos.zip`, com os resultados por semente e as probabilidades do teste final.
2. **Incerteza (bootstrap).**
   ```bash
   python scripts/bootstrap_mpc_todos_os_anos.py resultados_mpc_todos_os_anos.zip --out incerteza_todos_os_anos
   ```
   O script gera os IC95%, a distribuição bootstrap, o gráfico e um `metodo.json` com o SHA-256 do ZIP de entrada.
3. **Figura 1.** A figura compara o ROC-AUC médio de cada algoritmo em três situações: validação real no cenário B, validação real exposta ao SMOTE no cenário A e teste reservado no cenário A. Extraia o ZIP de resultados numa pasta e rode:
   ```bash
   python scripts/figura1.py <pasta_resultados> figura1.png
   ```

### Sobre o ambiente

O notebook local foi executado no Windows com as versões de `requirements.txt`. No Colab (Linux), os cenários A e B podem diferir a partir da terceira casa decimal, provavelmente por causa do desempate de vizinhos no SMOTE. O cenário C e as conclusões não mudam.

## Resultado principal

Com o SMOTE antecipado (A), a validação fica inflada. No Random Forest, o ROC-AUC médio é 0,77 na validação real exposta e 0,96 na validação mista (reais + sintéticos), mas cai para 0,61 no teste final. B e C ficam próximos entre validação e teste. No teste final, as diferenças A − B são muito pequenas (menos de 0,006 de ROC-AUC) diante do ganho aparente na validação.

Limitação: a divisão é aleatória por grupos, então o mesmo ano aparece no treino e no teste. O experimento não mede generalização para anos futuros.

## Licença

Código sob licença MIT (ver `LICENSE`). A base de dados segue a licença CC BY 4.0 do autor original.

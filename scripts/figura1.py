"""Refaz a Figura 1 no estilo da original, lendo os valores dos CSVs novos.
Uso: python figura1.py <pasta_resultados> <saida.png>
"""
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pasta, saida = sys.argv[1], sys.argv[2]
val = pd.read_csv(f"{pasta}/validacao_10_repeticoes.csv", index_col=0)
tes = pd.read_csv(f"{pasta}/teste_final_10_repeticoes.csv", index_col=0)
mv = val.groupby(["Algoritmo", "Cenário", "Validação"])["ROC-AUC"].mean()
mt = tes.groupby(["Algoritmo", "Cenário"])["ROC-AUC"].mean()

algs = ["Regressão logística", "Árvore de decisão", "Random Forest"]
series = [
    ("B: validação real", [mv[(a, "B", "Real")] for a in algs], "o", "#274C77", -0.2),
    ("A: validação real exposta", [mv[(a, "A", "Real exposta ao SMOTE")] for a in algs], "s", "#BD6C20", 0.0),
    ("A: teste reservado", [mt[(a, "A")] for a in algs], "D", "#16806A", 0.2),
]
for nome, v, *_ in series:
    print(nome, [round(x, 4) for x in v])

plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.1, 2.5))
for nome, v, marc, cor, desl in series:
    ax.scatter(v, [i + desl for i in range(3)], marker=marc, s=48, color=cor, label=nome, zorder=3)
ax.set_yticks(range(3), algs)
ax.set_ylim(2.45, -0.45)
ax.set_xlim(0.50, 0.80)
ax.set_xlabel("ROC-AUC médio nas dez sementes")
ax.grid(axis="x", color="#F0F0F0", lw=1, zorder=0)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=1, labelspacing=0.35, borderaxespad=0.2)
fig.tight_layout()
fig.savefig(saida, dpi=250)

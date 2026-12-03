"""Bootstrap pareado por grupos do teste; modelos e dez sementes fixos.
Uso: python bootstrap_mpc.py resultados_mpc.zip --out saida
Não treina modelos e não altera o notebook original.
"""
from pathlib import Path
import io
import json
import zipfile
import hashlib
from importlib.metadata import version
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

ALGORITMOS = ['Regressão logística', 'Árvore de decisão', 'Random Forest']
METRICAS = ['ROC-AUC', 'Average Precision', 'F1 das faltas']

def metricas_ponderadas(y, p, pesos):
    """Uma linha por reamostragem. Pesos inteiros equivalem a repetir linhas.
    Empates exatos nas probabilidades são tratados em blocos.
    """
    ordem = np.argsort(-p, kind='stable')
    ps, ys = p[ordem], y[ordem]
    inicio = np.r_[0, np.flatnonzero(np.diff(ps)) + 1]
    w = pesos[:, ordem]
    positivos = np.add.reduceat(w * ys, inicio, axis=1)
    negativos = np.add.reduceat(w * (1 - ys), inicio, axis=1)
    tp = np.cumsum(positivos, axis=1)
    fp = np.cumsum(negativos, axis=1)
    np_, nn = tp[:, -1], fp[:, -1]
    assert np.all(np_ > 0) and np.all(nn > 0)
    auc = (positivos * (nn[:, None] - fp + negativos / 2)).sum(axis=1) / (np_ * nn)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    ap = (positivos * precision).sum(axis=1) / np_
    positivo_previsto = p >= .5
    verdadeiros = (pesos * (y * positivo_previsto)).sum(axis=1)
    total_previsto = (pesos * positivo_previsto).sum(axis=1)
    f1 = 2 * verdadeiros / (np_ + total_previsto)
    return np.column_stack([auc, ap, f1])

def executar(zip_entrada, saida='incerteza_mpc_saida', b=2000, seed=73129):
    out = Path(saida)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_entrada) as z:
        pred = pd.read_csv(io.BytesIO(z.read('probabilidades_teste_final.csv')),
                           dtype={'grupo': 'uint64'}, float_precision='round_trip')
        teste = pd.read_csv(io.BytesIO(z.read('teste_final_10_repeticoes.csv')),
                            float_precision='round_trip')
    y = pred.faltou.to_numpy()
    grupos, inverso = np.unique(pred.grupo.to_numpy(), return_inverse=True)
    sementes = sorted(teste.Semente.unique())
    assert len(sementes) == 10 and len(pred) == 9895
    assert len(teste) == 90 and set(np.unique(y)) == {0, 1}
    rng = np.random.default_rng(seed)
    # Amostra G grupos com reposição; inclui todas as linhas de cada grupo.
    # Mesmos pesos para todos os cenários, modelos e sementes: comparação pareada.
    pesos_grupos = rng.multinomial(len(grupos), np.full(len(grupos), 1 / len(grupos)), size=b)
    pesos = pesos_grupos[:, inverso].astype(float)
    assert ((pesos @ y) > 0).all() and ((pesos @ (1-y)) > 0).all()
    boot = np.zeros((b, len(ALGORITMOS), 2, len(METRICAS)))
    ponto = np.zeros((len(ALGORITMOS), 2, len(METRICAS)))
    checagens = 0
    for ia, algoritmo in enumerate(ALGORITMOS):
        for ic, cenario in enumerate(['A', 'B']):
            for semente in sementes:
                p = pred[f'{algoritmo}__{cenario}__semente_{semente}'].to_numpy()
                assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
                m = metricas_ponderadas(y, p, np.ones((1, len(y))))[0]
                anterior = teste[(teste.Algoritmo == algoritmo) &
                                 (teste['Cenário'] == cenario) & (teste.Semente == semente)]
                assert len(anterior) == 1
                np.testing.assert_allclose(m, anterior[METRICAS].iloc[0].to_numpy(float), atol=1e-12, rtol=0)
                # Valida cálculo vetorizado contra scikit-learn, inclusive pesos e empates.
                for k in range(3):
                    ref = [roc_auc_score(y, p, sample_weight=pesos[k]),
                           average_precision_score(y, p, sample_weight=pesos[k]),
                           f1_score(y, p >= .5, sample_weight=pesos[k], zero_division=0)]
                    np.testing.assert_allclose(metricas_ponderadas(y, p, pesos[k:k+1])[0], ref,
                                               atol=1e-12, rtol=0)
                    checagens += 3
                ponto[ia, ic] += m / len(sementes)
                for inicio in range(0, b, 100):
                    fim = min(inicio + 100, b)
                    boot[inicio:fim, ia, ic] += metricas_ponderadas(y, p, pesos[inicio:fim]) / len(sementes)
        print(f'Concluído: {algoritmo}', flush=True)
    # Média das métricas das dez sementes; NÃO métrica da média das probabilidades.
    dif = boot[:, :, 0] - boot[:, :, 1]
    linhas, distribuicoes = [], {}
    for ia, algoritmo in enumerate(ALGORITMOS):
        for im, metrica in enumerate(METRICAS):
            inferior, superior = np.quantile(dif[:, ia, im], [.025, .975], method='linear')
            linhas.append({'Algoritmo': algoritmo, 'Métrica': metrica,
                           'Média A': ponto[ia, 0, im], 'Média B': ponto[ia, 1, im],
                           'Diferença A - B': ponto[ia, 0, im] - ponto[ia, 1, im],
                           'IC95 inferior': inferior, 'IC95 superior': superior,
                           'Inclui zero': bool(inferior <= 0 <= superior)})
            distribuicoes[f'{algoritmo}__{metrica}'] = dif[:, ia, im]
    resumo = pd.DataFrame(linhas)
    resumo.to_csv(out/'intervalos_teste_A_B.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(distribuicoes).to_csv(out/'distribuicao_bootstrap.csv', index=False)
    manifest = {'reamostragens': b, 'semente_bootstrap': seed, 'n_registros': len(y),
                'n_faltas': int(y.sum()), 'n_grupos': len(grupos),
                'sementes_modelos': [int(s) for s in sementes],
                'estimando': 'Média das diferenças A-B das métricas, dez sementes fixas',
                'IC': 'percentil 95%, marginal, exploratório, sem correção de multiplicidade',
                'condicional': 'Previsões/modelos e partição externa fixos; grupos de registros, não pacientes',
                'checagens_metricas_ponderadas': checagens,
                'sha256_zip_entrada': hashlib.sha256(Path(zip_entrada).read_bytes()).hexdigest(),
                'versoes': {p: version(p) for p in ['numpy','pandas','scikit-learn','matplotlib']}}
    (out/'metodo.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(9, 4.8))
    q = resumo[resumo['Métrica']=='ROC-AUC'].set_index('Algoritmo').loc[ALGORITMOS]
    for i, (alg, r) in enumerate(q.iterrows()):
        ax.plot([r['IC95 inferior'], r['IC95 superior']], [i,i], color='#2166ac', lw=3)
        ax.scatter(r['Diferença A - B'], i, s=65, color='#123958', zorder=3)
    ax.axvline(0, color='#666666', ls='--', lw=1)
    ax.set_yticks(range(3), ALGORITMOS)
    ax.invert_yaxis()
    ax.set_xlabel('Diferença de ROC-AUC no teste final (A − B)')
    ax.set_title('Comparação A − B no teste final', loc='left', fontweight='bold', pad=16)
    ax.grid(axis='x', alpha=.2)
    ax.set_ylim(2.5, -.5)
    fig.text(.03,.03,'Pontos: diferença média em 10 sementes. Barras: IC95% percentil; 2.000 reamostragens\n'
             'pareadas por grupos de registros. Modelos fixos; grupos não identificam pacientes.', fontsize=9)
    fig.tight_layout(rect=(0,.13,1,1))
    fig.savefig(out/'incerteza_roc_auc.png', dpi=200)
    fig.savefig(out/'incerteza_roc_auc.pdf')
    plt.close(fig)
    print(resumo.round(5).to_string(index=False), flush=True)
    return resumo

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip_entrada')
    parser.add_argument('--out', default='incerteza_mpc_saida')
    args = parser.parse_args()
    executar(args.zip_entrada, args.out)

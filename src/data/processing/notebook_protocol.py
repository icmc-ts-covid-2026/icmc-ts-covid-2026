"""Shared data preparation extracted unchanged from the model notebooks."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from src.data.processing.cases import process_cases


def criar_folds_progressivos(
    serie,
    normalizador,
    k=10,
    proporcao_treino=0.8,
    atraso=0,
    criar_validacao=False,
    normalizar_por_janela=False,
):
    """Divide prefixos cronológicos, com validação opcional no treino."""

    folds = []
    total = len(serie)

    for numero in range(1, k + 1):
        # Prefixos: 10%, 20%, ..., 100%, quando k=10.
        fim_prefixo = total * numero // k
        inicio_teste = int(fim_prefixo * proporcao_treino)
        fim_bloco_treino = inicio_teste - atraso
        fim_treino = fim_bloco_treino

        if criar_validacao:
            inicio_validacao = int(fim_bloco_treino * proporcao_treino)
            fim_treino = inicio_validacao - atraso

        if (
            fim_treino < 2
            or inicio_teste >= fim_prefixo
            or (criar_validacao and inicio_validacao >= fim_bloco_treino)
        ):
            raise ValueError(f"Dados insuficientes na etapa {numero}.")

        conjuntos = {"treino": serie.iloc[:fim_treino]}
        if criar_validacao:
            conjuntos["validacao"] = serie.iloc[
                inicio_validacao:fim_bloco_treino
            ]
        conjuntos["teste"] = serie.iloc[inicio_teste:fim_prefixo]

        # No modo local, o fit ocorre depois, em cada entrada.
        escala = clone(normalizador)
        if not normalizar_por_janela:
            escala.fit(conjuntos["treino"].to_numpy().reshape(-1, 1))
        fold = {
            "fold": numero,
            "fracao_serie": fim_prefixo / total,
            "normalizador": None if normalizar_por_janela else escala,
            "normalizador_base": escala,
            "normalizar_por_janela": normalizar_por_janela,
        }
        inicio = serie.index[0]
        for conjunto, trecho in conjuntos.items():
            fold[f"X_{conjunto}"] = (
                (trecho.index - inicio).days.to_numpy().reshape(-1, 1)
            )
            valores = trecho.to_numpy().reshape(-1, 1)
            fold[f"y_{conjunto}"] = (
                valores.ravel()
                if normalizar_por_janela
                else escala.transform(valores).ravel()
            )
            fold[f"datas_{conjunto}"] = trecho.index
        folds.append(fold)

    return folds


def criar_janelas_do_fold(fold, h=4, l=4):
    """Cria janelas com alvos inteiros em treino, validação ou teste."""
    if h < 1 or l < 1:
        raise ValueError("h e l devem ser positivos.")

    conjuntos = [
        nome
        for nome in ("treino", "validacao", "teste")
        if f"y_{nome}" in fold
    ]
    # Preserva os intervalos ausentes, incluindo possíveis atrasos.
    serie = (
        pd.concat(
            [
                pd.Series(fold[f"y_{nome}"], index=fold[f"datas_{nome}"])
                for nome in conjuntos
            ]
        )
        .sort_index()
        .asfreq("D")
    )

    entradas = {nome: [] for nome in conjuntos}
    alvos = {nome: [] for nome in conjuntos}
    linhas = []
    normalizadores = {nome: [] for nome in conjuntos}
    por_janela = fold.get("normalizar_por_janela", False)

    for inicio in range(len(serie) - h - l + 1):
        janela = serie.iloc[inicio : inicio + h + l]

        # Não atravessa dias ausentes, incluindo um possível atraso.
        if not np.isfinite(janela.to_numpy()).all():
            continue

        entrada = janela.iloc[:h]
        alvo = janela.iloc[h:]

        conjunto = next(
            (
                nome
                for nome in conjuntos
                if alvo.index[0] >= fold[f"datas_{nome}"][0]
                and alvo.index[-1] <= fold[f"datas_{nome}"][-1]
            ),
            None,
        )
        if conjunto is None:
            # Descarta alvos que misturam conjuntos.
            continue

        if por_janela:
            # Ajusta somente no passado observado, nunca no alvo.
            escala = clone(fold["normalizador_base"])
            escala.fit(entrada.to_numpy().reshape(-1, 1))
            entrada = pd.Series(
                escala.transform(entrada.to_numpy().reshape(-1, 1)).ravel(),
                index=entrada.index,
            )
            alvo = pd.Series(
                escala.transform(alvo.to_numpy().reshape(-1, 1)).ravel(),
                index=alvo.index,
            )
        else:
            escala = fold["normalizador"]
        normalizadores[conjunto].append(escala)
        entradas[conjunto].append(entrada.to_numpy())
        alvos[conjunto].append(alvo.to_numpy())

        linhas.append(
            {
                "Conjunto": conjunto,
                "Início entrada": entrada.index[0],
                "Fim entrada": entrada.index[-1],
                "Início alvo": alvo.index[0],
                "Fim alvo": alvo.index[-1],
                **{
                    f"entrada_{j + 1}": valor
                    for j, valor in enumerate(entrada)
                },
                **{f"alvo_{j + 1}": valor for j, valor in enumerate(alvo)},
            }
        )

    colunas = [
        "Conjunto",
        "Início entrada",
        "Fim entrada",
        "Início alvo",
        "Fim alvo",
        *[f"entrada_{j + 1}" for j in range(h)],
        *[f"alvo_{j + 1}" for j in range(l)],
    ]
    resultado = {
        "tabela": pd.DataFrame(linhas, columns=colunas),
        "normalizador": fold["normalizador"],
        "normalizar_por_janela": por_janela,
    }
    for conjunto in conjuntos:
        resultado[f"normalizadores_{conjunto}"] = normalizadores[conjunto]
        resultado[f"X_{conjunto}"] = np.asarray(
            entradas[conjunto], dtype=float
        ).reshape(-1, h)
        resultado[f"y_{conjunto}"] = np.asarray(
            alvos[conjunto], dtype=float
        ).reshape(-1, l)
    return resultado


def plotar_janelas(
    janelas,
    conjunto="treino",
    inicio=0,
    quantidade=4,
):
    """Mostra entradas e alvos de janelas consecutivas."""
    if conjunto not in ("treino", "validacao", "teste"):
        raise ValueError("Escolha 'treino', 'validacao' ou 'teste'.")
    if f"X_{conjunto}" not in janelas:
        raise ValueError(f"O conjunto {conjunto!r} não foi criado.")

    X = janelas[f"X_{conjunto}"]
    y = janelas[f"y_{conjunto}"]

    if quantidade < 1:
        raise ValueError("quantidade deve ser positiva.")

    if not 0 <= inicio < len(X):
        raise ValueError(
            f"O conjunto tem {len(X)} janelas; " "escolha um início válido."
        )

    tabela = (
        janelas["tabela"]
        .loc[lambda df: df["Conjunto"] == conjunto]
        .reset_index(drop=True)
    )

    fim = min(inicio + quantidade, len(X))
    indices = range(inicio, fim)

    fig, axes = plt.subplots(
        len(indices),
        1,
        figsize=(12, 3 * len(indices)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    for ax, indice in zip(axes.ravel(), indices):
        linha = tabela.iloc[indice]

        datas_entrada = pd.date_range(
            linha["Início entrada"],
            periods=X.shape[1],
            freq="D",
        )
        datas_alvo = pd.date_range(
            linha["Início alvo"],
            periods=y.shape[1],
            freq="D",
        )

        ax.plot(
            datas_entrada,
            X[indice],
            color="tab:blue",
            marker="o",
            label=f"Entrada: {X.shape[1]} dias",
        )
        ax.plot(
            datas_alvo,
            y[indice],
            color="tab:orange",
            marker="o",
            label=f"Alvo: {y.shape[1]} dias",
        )

        # Fronteira entre passado observado e futuro a prever.
        fronteira = linha["Fim entrada"] + pd.Timedelta(hours=12)
        ax.axvline(
            fronteira,
            color="gray",
            linestyle="--",
            label="Separação entrada/alvo",
        )

        ax.set(
            title=f"{conjunto.capitalize()} — janela {indice}",
            ylabel="Valor normalizado",
        )
        ax.legend(loc="best")
        ax.grid(alpha=0.3)

    axes[-1, 0].set_xlabel("Data")
    fig.autofmt_xdate()
    fig.tight_layout()
    plt.show()

    return fig, axes


def preparar_dados_modelo(
    arquivo,
    *,
    normalizador=None,
    normalizar_por_janela=False,
    k=10,
    proporcao_treino=0.8,
    atraso=0,
    criar_validacao=True,
    indice_fold=3,
    h=30,
    l=30,
    city=None,
    as_of=None,
    diagnosis_delay=5,
    recovery_days=14,
    visualize=False,
    corte=None,
    inicio=0,
    quantidade=4,
):
    """Carrega casos, cria folds e janelas e, opcionalmente, os gráficos.

    indice_fold começa em zero. normalizador=None usa MinMaxScaler.
    corte marca apenas os gráficos; as_of limita os dados processados.
    Sem corte explícito, usa o início do teste do fold selecionado.
    inicio e quantidade selecionam as janelas mostradas por conjunto.
    normalizar_por_janela ajusta um scaler por entrada de h dias,
    reutilizado no alvo de l dias, inclusive em validacao e teste.
    Nesse modo, folds guardam valores brutos; janelas, normalizados.
    Retorna um dicionário com dados, serie, folds e janelas.
    """
    inteiros = {
        "k": (k, 1),
        "atraso": (atraso, 0),
        "indice_fold": (indice_fold, 0),
        "h": (h, 1),
        "l": (l, 1),
        "inicio": (inicio, 0),
        "quantidade": (quantidade, 1),
    }
    for nome, (valor, minimo) in inteiros.items():
        if (
            not isinstance(valor, int)
            or isinstance(valor, bool)
            or valor < minimo
        ):
            raise ValueError(f"{nome} deve ser inteiro >= {minimo}.")
    if indice_fold >= k:
        raise ValueError("indice_fold deve estar entre 0 e k - 1.")
    if not 0 < proporcao_treino < 1:
        raise ValueError("proporcao_treino deve estar entre 0 e 1.")
    if not isinstance(criar_validacao, bool) or not isinstance(
        visualize, bool
    ):
        raise ValueError("criar_validacao e visualize devem ser booleanos.")

    if not isinstance(normalizar_por_janela, bool):
        raise ValueError("normalizar_por_janela deve ser booleano.")

    dados = process_cases(
        arquivo,
        city=city,
        as_of=as_of,
        diagnosis_delay=diagnosis_delay,
        recovery_days=recovery_days,
    )
    serie = dados["active_cases"].astype(float)
    folds = criar_folds_progressivos(
        serie=serie,
        normalizador=MinMaxScaler() if normalizador is None else normalizador,
        k=k,
        proporcao_treino=proporcao_treino,
        atraso=atraso,
        criar_validacao=criar_validacao,
        normalizar_por_janela=normalizar_por_janela,
    )
    fold = folds[indice_fold]
    janelas = criar_janelas_do_fold(fold=fold, h=h, l=l)
    resultado = {
        "dados": dados,
        "serie": serie,
        "folds": folds,
        "janelas": janelas,
    }
    if not visualize:
        return resultado

    corte = fold["datas_teste"][0] if corte is None else pd.Timestamp(corte)
    if pd.isna(corte):
        raise ValueError("corte deve ser uma data válida.")
    prop = proporcao_treino
    H, L = h, l
    fim_treino = corte - pd.Timedelta(days=atraso)
    inicio_treino = fim_treino - pd.Timedelta(days=H - 1)
    fim_teste = corte + pd.Timedelta(days=L)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dados.index, dados["active_cases"], label="Casos ativos")
    ax.axvline(corte, color="red", linestyle="--", label="Data de corte")

    ax.set(
        title="Casos ativos — série selecionada",
        xlabel="Data",
        ylabel="Número de casos",
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(
        dados.index,
        dados["active_cases"],
        color="black",
        label="Casos ativos",
    )

    ax.axvspan(
        inicio_treino,
        fim_treino,
        color="tab:blue",
        alpha=0.2,
        label=f"Treino: {H} dias",
    )

    if atraso > 0:
        ax.axvspan(
            fim_treino,
            corte,
            color="grey",
            alpha=0.3,
            label=f"Atraso: {atraso} dias",
        )

    if L > 0:
        ax.axvspan(
            corte,
            fim_teste,
            color="tab:orange",
            alpha=0.2,
            label=f"Teste: {L} dias",
        )

    ax.axvline(
        corte,
        color="red",
        linestyle="--",
        label=f"Corte: {corte.date()}",
    )

    # Aproxima o gráfico da região de treino e teste.
    ax.set_xlim(
        inicio_treino - pd.Timedelta(days=7),
        fim_teste + pd.Timedelta(days=7),
    )

    ax.set(
        title=f"Casos ativos — H={H}, L={L}, atraso={atraso}",
        xlabel="Data",
        ylabel="Número de casos",
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(10, 5))
    cores = {
        "treino": "tab:blue",
        "validacao": "tab:green",
        "teste": "tab:orange",
    }
    rotulos = {"treino": "Treino", "validacao": "Validação", "teste": "Teste"}

    for fold in folds:
        numero = fold["fold"]
        for conjunto, cor in cores.items():
            if f"X_{conjunto}" not in fold:
                continue
            dias = fold[f"X_{conjunto}"].ravel()
            ax.barh(
                numero,
                dias[-1] - dias[0] + 1,
                left=dias[0],
                color=cor,
                label=rotulos[conjunto] if numero == 1 else None,
            )

    proporcoes = (
        [prop**2, prop * (1 - prop), 1 - prop]
        if criar_validacao
        else [prop, 1 - prop]
    )
    divisao = "/".join(f"{p:.0%}" for p in proporcoes)
    ax.set(
        title=f"Prefixos crescentes com divisão {divisao} (antes dos atrasos)",
        xlabel="Dias desde o início da série",
        ylabel="Etapa",
    )
    ax.set_yticks(range(1, len(folds) + 1))
    ax.invert_yaxis()
    ax.legend()
    plt.tight_layout()
    plt.show()

    for conjunto in ("treino", "validacao", "teste"):
        if f"X_{conjunto}" not in janelas:
            continue
        if len(janelas[f"X_{conjunto}"]) == 0:
            print(f"Sem janelas de {conjunto} para h={h} e l={l}.")
            continue
        plotar_janelas(
            janelas,
            conjunto=conjunto,
            inicio=inicio,
            quantidade=quantidade,
        )
    return resultado


def undo_scaling(values, scaler):
    """Restore original units with one scaler or one scaler per row."""
    values = np.asarray(values)

    if isinstance(scaler, (list, tuple)):
        if values.ndim != 2 or len(values) != len(scaler):
            raise ValueError(
                "Provide one scaler per row of a two-dimensional array."
            )

        if len(values) == 0:
            return values.copy()

        return np.stack(
            [
                row_scaler.inverse_transform(row.reshape(-1, 1)).ravel()
                for row, row_scaler in zip(values, scaler)
            ]
        )

    if scaler is None:
        raise ValueError("Provide the matching scalers for this dataset.")

    return scaler.inverse_transform(values.reshape(-1, 1)).reshape(
        values.shape
    )

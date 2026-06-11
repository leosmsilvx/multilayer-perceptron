import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


ENTRADAS = 4
SAIDAS = 3
NEURONIOS_OCULTOS = 15
MIN_ERRO = 10**-6
TAXA_APRENDIZADO = 0.1
EPOCAS = 15000
LIMIAR_SAIDA = 0.5
SEMENTE = None


def carregar_dados(caminho, entradas=ENTRADAS, saidas=SAIDAS):
    dados = np.loadtxt(caminho, skiprows=1)
    if dados.ndim == 1:
        dados = dados.reshape(1, -1)

    if dados.shape[1] < entradas + 1:
        raise ValueError(
            f"{caminho} deve possuir ao menos {entradas} entradas e uma saida."
        )

    X = dados[:, :entradas]

    if dados.shape[1] >= entradas + saidas:
        y = dados[:, entradas : entradas + saidas]
    else:
        y = codificar_classes(dados[:, entradas], saidas)

    if y.shape[1] != saidas:
        raise ValueError(f"{caminho} deve possuir {saidas} saidas desejadas.")

    return X, y


def codificar_classes(rotulos, saidas):
    rotulos = rotulos.astype(int)
    menor_rotulo = rotulos.min()
    if menor_rotulo == 1:
        rotulos = rotulos - 1

    if rotulos.min() < 0 or rotulos.max() >= saidas:
        raise ValueError(
            f"Rotulos devem estar entre 0 e {saidas - 1} ou entre 1 e {saidas}."
        )

    y = np.zeros((len(rotulos), saidas))
    y[np.arange(len(rotulos)), rotulos] = 1
    return y


def sigmoid(u):
    return 1 / (1 + np.exp(-u))


def derivada_sigmoid(y):
    return y * (1 - y)


def inicializar_pesos(entrada, oculta, saida, rng):
    W1 = rng.uniform(-0.5, 0, size=(entrada, oculta))
    b1 = np.full((1, oculta), -1.0)

    W2 = rng.uniform(-0.5, 0, size=(oculta, saida))
    b2 = np.full((1, saida), -1.0)

    return W1, b1, W2, b2


def forward(X, W1, b1, W2, b2):
    z1 = np.dot(X, W1) + b1
    a1 = sigmoid(z1)

    z2 = np.dot(a1, W2) + b2
    y_pred = sigmoid(z2)

    return z1, a1, z2, y_pred


def calcular_erro(y_real, y_pred):
    erro = y_real - y_pred
    mse = np.mean(erro**2)

    return erro, mse


def backpropagation(X, y_real, y_pred, a1, W2, taxa_aprendizado, W1, b1, b2):
    d_saida = (y_real - y_pred) * derivada_sigmoid(y_pred)

    erro_oculta = d_saida.dot(W2.T)
    d_oculta = erro_oculta * derivada_sigmoid(a1)

    W2 += a1.T.dot(d_saida) * taxa_aprendizado
    b2 += np.sum(d_saida, axis=0, keepdims=True) * taxa_aprendizado

    W1 += X.T.dot(d_oculta) * taxa_aprendizado
    b1 += np.sum(d_oculta, axis=0, keepdims=True) * taxa_aprendizado

    return W1, b1, W2, b2


def treinar_rede(
    X_train,
    y_train,
    entrada=ENTRADAS,
    oculta=NEURONIOS_OCULTOS,
    saida=SAIDAS,
    taxa_aprendizado=TAXA_APRENDIZADO,
    epocas=EPOCAS,
    min_erro=MIN_ERRO,
    semente=SEMENTE,
    verbose=True,
):
    rng = np.random.default_rng(semente)
    W1, b1, W2, b2 = inicializar_pesos(entrada, oculta, saida, rng)
    mse_anterior = np.inf
    historico_mse = []

    for epoca in range(epocas):
        _, a1, _, y_pred = forward(X_train, W1, b1, W2, b2)
        _, mse = calcular_erro(y_train, y_pred)
        historico_mse.append(mse)

        diferenca = abs(mse_anterior - mse)
        if verbose and (epoca == 0 or (epoca + 1) % 500 == 0):
            print(
                f"Epoca {epoca + 1:05d} | MSE = {mse:.8f} | "
                f"Diferenca = {diferenca:.8f}"
            )

        if diferenca < min_erro:
            if verbose:
                print(f"Treinamento encerrado na epoca {epoca + 1}.")
            break

        mse_anterior = mse
        W1, b1, W2, b2 = backpropagation(
            X_train, y_train, y_pred, a1, W2, taxa_aprendizado, W1, b1, b2
        )

    return W1, b1, W2, b2, historico_mse


def pos_processar_saidas(y_pred, limiar=LIMIAR_SAIDA):
    saidas_binarias = (y_pred >= limiar).astype(int)
    classes = np.argmax(y_pred, axis=1)

    for indice, linha in enumerate(saidas_binarias):
        if np.sum(linha) == 1:
            classes[indice] = np.argmax(linha)

    y_processado = np.zeros_like(saidas_binarias)
    y_processado[np.arange(len(classes)), classes] = 1
    return y_processado, classes


def obter_classes(y):
    return np.argmax(y, axis=1)


def matriz_confusao(y_real, y_pred_classes, total_classes=SAIDAS):
    classes_reais = obter_classes(y_real)
    matriz = np.zeros((total_classes, total_classes), dtype=int)

    for real, predito in zip(classes_reais, y_pred_classes):
        matriz[real, predito] += 1

    return matriz


def calcular_metricas(matriz):
    total = matriz.sum()
    acertos = int(np.trace(matriz))
    erros = int(total - acertos)
    acuracia = acertos / total if total else 0.0

    sensibilidade = []
    especificidade = []
    precisao = []

    for classe in range(matriz.shape[0]):
        vp = matriz[classe, classe]
        fn = matriz[classe, :].sum() - vp
        fp = matriz[:, classe].sum() - vp
        vn = total - vp - fn - fp

        sensibilidade.append(vp / (vp + fn) if (vp + fn) else 0.0)
        especificidade.append(vn / (vn + fp) if (vn + fp) else 0.0)
        precisao.append(vp / (vp + fp) if (vp + fp) else 0.0)

    return {
        "acertos": acertos,
        "erros": erros,
        "acuracia": acuracia,
        "sensibilidade": np.array(sensibilidade),
        "especificidade": np.array(especificidade),
        "precisao": np.array(precisao),
    }


def imprimir_resultados(nome_rede, matriz, metricas):
    print(f"\n===== {nome_rede} =====")
    print("Matriz de confusao (linhas = real, colunas = predito):")
    print(matriz)
    print(f"N acertos: {metricas['acertos']}")
    print(f"N erros: {metricas['erros']}")
    print(f"Acuracia: {metricas['acuracia'] * 100:.2f}%")

    for classe in range(len(metricas["sensibilidade"])):
        print(
            f"Classe {classe + 1}: "
            f"Sensibilidade = {metricas['sensibilidade'][classe] * 100:.2f}% | "
            f"Especificidade = {metricas['especificidade'][classe] * 100:.2f}% | "
            f"Precisao = {metricas['precisao'][classe] * 100:.2f}%"
        )

    print(
        "Medias: "
        f"Sensibilidade = {np.mean(metricas['sensibilidade']) * 100:.2f}% | "
        f"Especificidade = {np.mean(metricas['especificidade']) * 100:.2f}% | "
        f"Precisao = {np.mean(metricas['precisao']) * 100:.2f}%"
    )


def avaliar_rede(nome_rede, X_val, y_val, W1, b1, W2, b2):
    _, _, _, y_pred = forward(X_val, W1, b1, W2, b2)
    y_processado, classes_preditas = pos_processar_saidas(y_pred)
    matriz = matriz_confusao(y_val, classes_preditas)
    metricas = calcular_metricas(matriz)
    imprimir_resultados(nome_rede, matriz, metricas)

    print("\nAmostras de validacao:")
    for indice, (real, predito, saidas) in enumerate(
        zip(obter_classes(y_val), classes_preditas, y_processado), start=1
    ):
        print(
            f"Amostra {indice:03d} | Esperado: Classe {real + 1} | "
            f"Predito: Classe {predito + 1} | Saida: {saidas}"
        )

    return matriz, metricas


def salvar_grafico_mse(historico_mse, caminho):
    if plt is None:
        print(f"Matplotlib nao instalado. Grafico nao gerado: {caminho}")
        return

    indices = np.arange(1, len(historico_mse) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(indices, historico_mse)
    plt.title("Erro quadratico medio por epoca")
    plt.xlabel("Epoca")
    plt.ylabel("MSE")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close()


def separar_treino_validacao(X, y, proporcao_treino=0.8, semente=SEMENTE):
    rng = np.random.default_rng(semente)
    indices = rng.permutation(len(X))
    tamanho_treino = int(len(X) * proporcao_treino)

    indices_treino = indices[:tamanho_treino]
    indices_validacao = indices[tamanho_treino:]

    return X[indices_treino], y[indices_treino], X[indices_validacao], y[indices_validacao]


def gerar_semente_aleatoria():
    return int(np.random.default_rng().integers(0, np.iinfo(np.uint32).max))


def executar_etapa_1():
    X_train, y_train = carregar_dados("dados-treinamento.txt")
    X_val, y_val = carregar_dados("dados-validacao.txt")

    print("\n### Etapa 1 - Treinamento com subconjuntos disponibilizados")
    semente_treinamento = gerar_semente_aleatoria()
    print(f"Semente aleatoria do treinamento: {semente_treinamento}")
    W1, b1, W2, b2, historico_mse = treinar_rede(
        X_train, y_train, semente=semente_treinamento
    )
    salvar_grafico_mse(historico_mse, "grafico_mse_etapa_1.png")
    avaliar_rede("Rede etapa 1", X_val, y_val, W1, b1, W2, b2)


def executar_validacao_cruzada(repeticoes=5):
    X_train, y_train = carregar_dados("dados-treinamento.txt")
    X_val, y_val = carregar_dados("dados-validacao.txt")
    X_total = np.vstack((X_train, X_val))
    y_total = np.vstack((y_train, y_val))

    print("\n### Etapa 3 - Validacao cruzada")
    for repeticao in range(1, repeticoes + 1):
        semente_divisao = gerar_semente_aleatoria()
        semente_treinamento = gerar_semente_aleatoria()
        print(
            f"Rede validacao cruzada {repeticao} | "
            f"Semente divisao = {semente_divisao} | "
            f"Semente treinamento = {semente_treinamento}"
        )
        X_treino, y_treino, X_validacao, y_validacao = separar_treino_validacao(
            X_total, y_total, semente=semente_divisao
        )

        W1, b1, W2, b2, historico_mse = treinar_rede(
            X_treino, y_treino, semente=semente_treinamento, verbose=False
        )
        salvar_grafico_mse(historico_mse, f"grafico_mse_validacao_{repeticao}.png")
        avaliar_rede(
            f"Rede validacao cruzada {repeticao}",
            X_validacao,
            y_validacao,
            W1,
            b1,
            W2,
            b2,
        )


def main():
    executar_etapa_1()
    executar_validacao_cruzada()


if __name__ == "__main__":
    main()

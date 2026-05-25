import numpy as np
import matplotlib.pyplot as plt


def carregar_dados(caminho):
    dados = np.loadtxt(caminho, skiprows=1)

    X = dados[:, 0:3]
    y = dados[:, 3].reshape(-1, 1)

    return X, y


def sigmoid(u):
    return 1 / (1 + np.exp(-u))


def derivada_sigmoid(y):
    return y * (1 - y)


def inicializar_pesos(entrada, oculta, saida):
    W1 = np.random.uniform(-0.5, 0, size=(entrada, oculta))
    b1 = np.full((1, oculta), -1.0)

    W2 = np.random.uniform(-0.5, 0, size=(oculta, saida))
    b2 = np.full((1, saida), -1.0)

    print(W1, W2)

    return W1, b1, W2, b2


def forward(X, W1, b1, W2, b2):
    z1 = np.dot(X, W1) + b1
    a1 = sigmoid(z1)

    # Camada de saída
    z2 = np.dot(a1, W2) + b2
    y_pred = sigmoid(z2)

    return z1, a1, z2, y_pred


def calcular_erro(y_real, y_pred):
    erro = y_real - y_pred
    mse = np.mean(erro**2)

    return erro, mse


def backpropagation(X, y_real, y_pred, a1, W2, taxa_aprendizado, W1, b1, b2):

    # Gradiente da saída
    d_saida = (y_real - y_pred) * derivada_sigmoid(y_pred)

    # Erro da camada oculta
    erro_oculta = d_saida.dot(W2.T)

    # Gradiente da camada oculta
    d_oculta = erro_oculta * derivada_sigmoid(a1)

    # Atualização dos pesos da saída
    W2 += a1.T.dot(d_saida) * taxa_aprendizado
    b2 += np.sum(d_saida, axis=0, keepdims=True) * taxa_aprendizado

    # Atualização dos pesos da camada oculta
    W1 += X.T.dot(d_oculta) * taxa_aprendizado
    b1 += np.sum(d_oculta, axis=0, keepdims=True) * taxa_aprendizado

    return W1, b1, W2, b2


def treinar_rede(X_train, y_train, entrada, oculta, saida, taxa_aprendizado, epocas):
    mseAnterior = 9999;
    W1, b1, W2, b2 = inicializar_pesos(entrada, oculta, saida)

    for epoca in range(epocas):
        z1, a1, z2, y_pred = forward(X_train, W1, b1, W2, b2)

        erro, mse = calcular_erro(y_train, y_pred)

        print(f"Época {epoca} | MSE = {mse:.8f} | MSE Anterior = {mseAnterior:.8f} | Diferença = {abs(mseAnterior - mse):.8f}")
        if abs(mseAnterior - mse) < min_erro:
            break
        else: 
            mseAnterior = mse


        W1, b1, W2, b2 = backpropagation(
            X_train, y_train, y_pred, a1, W2, taxa_aprendizado, W1, b1, b2
        )

    return W1, b1, W2, b2


def validar_rede(X_val, y_val, W1, b1, W2, b2):
    _, _, _, y_pred = forward(X_val, W1, b1, W2, b2)

    mse = np.mean((y_val - y_pred) ** 2)

    print("\n===== VALIDAÇÃO =====")
    print(f"MSE Validação: {mse:.6f}")

    for i in range(len(X_val)):
        print(f"Esperado: {y_val[i][0]:.4f} | Predito: {y_pred[i][0]:.4f}")

    esperado = y_val.ravel()
    predito = y_pred.ravel()
    indices = np.arange(len(esperado))

    plt.figure(figsize=(10, 7))

    plt.plot(indices, esperado, marker="o", label="Esperado")
    plt.plot(indices, predito, marker="s", label="Predito")
    plt.title("Esperado vs. Predito")
    plt.xlabel("Amostra")
    plt.ylabel("Valor")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("grafico_validacao.png", dpi=300, bbox_inches="tight")
    plt.show()


X_train, y_train = carregar_dados("dados-treinamento.txt")
X_val, y_val = carregar_dados("dados-validacao.txt")

entrada = 3
oculta = 10
saida = 1
min_erro = 10**(-6)
taxa_aprendizado = 0.1
epocas = 15000

W1, b1, W2, b2 = treinar_rede(
    X_train, y_train, entrada, oculta, saida, taxa_aprendizado, epocas
)

validar_rede(X_val, y_val, W1, b1, W2, b2)

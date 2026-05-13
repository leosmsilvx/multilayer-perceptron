import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler


def carregar_dados(caminho):
    dados = np.loadtxt(caminho, skiprows=1)

    X = dados[:, 0:3]
    y = dados[:, 3]

    return X, y


X_train, y_train = carregar_dados("dados-treinamento.txt")

X_valid, y_valid = carregar_dados("dados-validacao.txt")

scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_train = scaler_X.fit_transform(X_train)
X_valid = scaler_X.transform(X_valid)

y_train = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
y_valid = scaler_y.transform(y_valid.reshape(-1, 1)).ravel()

mlp = MLPRegressor(
    hidden_layer_sizes=(10,),
    activation="logistic",  # sigmoid
    solver="sgd",  # gradiente descendente
    learning_rate_init=0.1,
    alpha=0.0,
    max_iter=10000,
    tol=1e-6,
    random_state=1,
)

mlp.fit(X_train, y_train)

previsoes = mlp.predict(X_valid)

previsoes = scaler_y.inverse_transform(previsoes.reshape(-1, 1)).ravel()
y_valid_original = scaler_y.inverse_transform(y_valid.reshape(-1, 1)).ravel()

erro = mean_squared_error(y_valid_original, previsoes)

print("Erro quadrático médio:")
print(erro)

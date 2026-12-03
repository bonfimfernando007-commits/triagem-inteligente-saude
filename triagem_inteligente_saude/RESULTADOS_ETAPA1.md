# Relatório de experimentos — Etapa 1 (3.1)

## Objetivo
Demonstrar fundamentos operacionais de um perceptron e de uma MLP com gradiente descendente, retropropagação, três funções de ativação e problema XOR. **Dados e rótulos sintéticos, não clínicos.**

## Configuração do experimento
- 2.400 registros sintéticos em 4 atributos: temperatura, frequência cardíaca, saturação e idade.
- Rótulos definidos por função matemática arbitrária; **não correspondem a prioridade clínica real**.
- Divisão 70% treino (1.680), 15% validação (360), 15% teste (360), estratificada antes de qualquer normalização.
- Semente 42, MLP `4 → 24 → 3`, softmax de saída, entropia cruzada, gradiente descendente em minibatches de 64.
- 140 épocas, taxa de aprendizado 0,065, mesmos tamanhos de camadas e conjuntos para todas as funções.

## Comparação das funções de ativação

| Ativação | Parâmetros | Acurácia treino | Acurácia validação | Perda validação |
|---|---:|---:|---:|---:|
| Sigmoide | 195 | 99,23% | 98,61% | 0,1037 |
| Tanh | 195 | 99,70% | 99,44% | 0,0409 |
| ReLU | 195 | 99,70% | 98,33% | 0,0463 |

A escolha é feita **somente** pela validação: `tanh`. Resultado do teste final: acurácia **98,89%** e F1 macro **98,90%**, calculados em 360 registros sintéticos. Não interpretar esses números como desempenho de saúde real: os exemplos foram gerados a partir de uma regra matemática que a rede aprendeu a aproximar.

Matriz de confusão do teste (linhas = rótulos reais; colunas = predições):

| | Classe 0 | Classe 1 | Classe 2 |
|---|---:|---:|---:|
| Classe 0 | 91 | 2 | 0 |
| Classe 1 | 0 | 138 | 1 |
| Classe 2 | 0 | 1 | 127 |

Os dados completos estão em `experimentos/resumo_etapa1.json` e `experimentos/resultados_etapa1.csv` e são reproduzíveis com `python main.py --acao etapa1`.

## XOR

| Rede | Acurácia observada nos 4 exemplos do XOR |
|---|---:|
| Perceptron linear | 50% |
| MLP com camada oculta, tanh | 100% |

**Motivo:** XOR não é linearmente separável; um perceptron de camada única aprende uma fronteira linear, incapaz de separar os quatro pontos. Uma MLP com camada oculta e ativação não linear combina fronteiras e pode representar XOR.

## Propagação direta e retropropagação (derivação resumida)

Defina `X` (lote de entradas), `W1`, `b1`, `W2`, `b2`, ativação `f` e alvos one-hot `Y`:

1. `Z1 = X @ W1 + b1`.
2. `A1 = f(Z1)`.
3. `Z2 = A1 @ W2 + b2` e `P = softmax(Z2)`.
4. Entropia cruzada média: `L = -(1/n) Σ_i log(P[i, y_i])`.
5. `dZ2 = (P - Y) / n`.
6. `dW2 = A1.T @ dZ2`; `db2 = Σ_lote dZ2`.
7. `dZ1 = (dZ2 @ W2.T) * f'(Z1)`.
8. `dW1 = X.T @ dZ1`; `db1 = Σ_lote dZ1`.
9. Para todo parâmetro: `theta <- theta - taxa * dtheta`.

As derivadas analíticas da MLP são comparadas a derivadas por diferenças finitas em `testes/test_fundamentos.py`.

## Desaparecimento do gradiente

A retropropagação multiplica derivadas por várias camadas. A derivada da sigmoide vale no máximo 0,25; em redes profundas, a multiplicação repetida de valores pequenos pode fazer o gradiente ficar próximo de zero, atrasando atualizações das camadas iniciais. `tanh` também pode saturar, enquanto ReLU mantém derivada 1 para entradas positivas, embora tenha derivada zero para negativas. Este experimento com **apenas uma camada oculta** não demonstra isoladamente o desaparecimento de gradientes em redes profundas; serve para comparar funções e discutir o mecanismo.

## Limitações e próximos passos

- Rótulos sintéticos arbitrários: não são validados por protocolo de triagem.
- Acurácia elevada resulta de aprender uma regra construída para o exercício, não de avaliar pacientes reais.
- Para a entrega final, ainda faltam as etapas 3.2 a 3.5, testes de CNN e tokenizador, relatório final e defesa.

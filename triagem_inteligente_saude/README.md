# Triagem Inteligente em Saúde — Grupo 1

Projeto experimental acadêmico em Python. **Não usar em pacientes; não substitui triagem profissional**.

## 1. Instalar e preparar

Preferir Python **3.11 ou 3.12 em 64 bits** por maior compatibilidade geral. Criar um ambiente virtual na pasta deste README:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Se `py -3.12` não estiver disponível, utilize um Python compatível instalado ou execute o núcleo com `python -m pip install -r requirements_basico.txt`. O treinamento completo exige TensorFlow e PyTorch.

## 2. Radiografias

Obter o arquivo **pneumoniamnist.npz** de MedMNIST (PneumoniaMNIST), respeitando a licença e citando a origem. Colocar em `dados/pneumoniamnist.npz`. O projeto **não baixa automaticamente** radiografias e não inventa dados de exames.

## 3. Rodar de dentro da pasta triagem_inteligente_saude

```powershell
python main.py --acao testes
python main.py --acao xor
python main.py --acao etapa1
python main.py --acao imagens
python main.py --acao textos
python main.py --acao finetuning
python main.py --acao pytorch
python main.py --acao embeddings
python main.py --acao demonstracao
python main.py --acao inferencia --texto "Estou com febre persistente e cansaço" --indice 0
```

Cada treinamento salva métricas em `experimentos/`, imagens em `experimentos/graficos/` e pesos em `modelos_salvos/`. Para rodar a etapa sem terminal na pasta correta, primeiro navegue até a pasta que contém `main.py`.

## 4. Mapeamento com a ementa

- 3.1 `fundamentos/` + `treino/etapa1.py`: perceptron, MLP, backpropagation, XOR, ativações.
- 3.2 `modelos/cnn_tf.py`, `dados/imagens.py`, `treino/etapa2_imagens.py`: CNN, MLP, augmentação, filtros.
- 3.3 `modelos/texto_tf.py`, `dados/textos.py`, `treino/etapa2_textos.py`: tokenização, LSTM e Transformer.
- 3.4 `treino/etapa3_finetuning.py`, `modelos/cnn_torch.py`, `treino/etapa3_pytorch.py`, `modelos/embeddings.py`: 3 estratégias, PyTorch e embeddings.
- 3.5 `avaliacao/`, `MODEL_CARD.md` e `RELATORIO_BASE.md`: interpretação, métricas, ética.
- Duas funcionalidades complementares: alerta de baixa confiança e painel didático (`dominio/complementares.py`).

## 5. Verificações e limitações

O ZIP histórico enviado pelo grupo só tinha Etapa 1; os módulos novos foram reconstruídos. **Os treinamentos TensorFlow ainda precisam ser executados/validados no notebook**; não registrar métricas imaginárias. Os relatos são gerados de templates, então podem gerar generalização enganosa. O modelo `.pt` é salvo via `torch.save` para evitar `torch.jit.trace` em Python 3.14; a exportação TorchScript, se exigida literalmente, deve ser testada em ambiente suportado antes da entrega.

O relatório final precisa ser atualizado com resultados reais, gráfico Grad-CAM, testes, avaliação de erros, análise por subgrupos e declaração de uso de IA. Não copiar dados pessoais de pacientes. A defesa requer execução de inferência ao vivo com imagem e texto após treinar os modelos.

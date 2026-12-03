# Plano do Trabalho Final — Triagem Inteligente em Saúde

**Disciplina**: Deep Learning e Machine Learning  
**Entrega**: 11/12/2026 às 23h59; **defesa**: 11/12/2026.  
**Peso**: 4,0 pontos; defesa individual: 0,4 ponto.

## Objetivo
Criar protótipo acadêmico em Python que analise radiografias de tórax (classificação binária), relatos sintéticos de sintomas (prioridade) e sinais vitais fictícios, com explicação e revisão humana. **Nunca diagnosticar ou priorizar pacientes reais**.

## Matriz de requisitos obrigatórios

| Ementa | Módulo planejado | Experimento obrigatório |
|---|---|---|
| 3.1 | `fundamentos/perceptron_numpy.py`, `mlp_numpy.py`, `ativacoes.py` | XOR + sigmoide/tanh/ReLU + curvas + gradiente |
| 3.2 | `modelos/cnn_tf.py`, `cnn_torch.py` | CNN própria × MLP de pixels, augmentation, parâmetros, tempo, Grad-CAM |
| 3.3 | `modelos/rnn.py`, `transformer.py` | limpeza, tokenização, padding; LSTM × Transformer nos mesmos relatos |
| 3.4 | `modelos/finetuning.py`, `embeddings.py` | ResNet-18: do zero × congelada × ajuste parcial; busca similar; PCA/t-SNE; TF × Torch, exportação |
| 3.5 | `avaliacao/metricas.py`, `interpretacao.py`, `vies.py` | matriz, recall pneumonia, precisão/F1 por classe e macro, ROC/AUC, Grad-CAM, texto/LIME, erro, viés, Model Card |
| Testes | `testes/test_*.py` | >=4 componentes, casos-limite, gradiente numérico, tolerância ±1 p.p. |

## Funcionalidades complementares sugeridas (grupo com 5)
1. Aviso de **baixa confiança** e revisão humana.
2. **Painel de estatísticas** das triagens demonstrativas.

## Dados
- Radiografias: PneumoniaMNIST (MedMNIST), respeitando a licença, origem e split oficial.
- Texto: ao menos 1.500 relatos sintéticos em português com prioridade rotulada e justificativa do processo de rotulagem.
- Sinais vitais: dados sintéticos, classificações definidas matematicamente só para experimento didático.
- Nenhum dado pessoal real. Separar treino, validação e teste ANTES do pré-processamento.

## Etapas
1. **Fundamentos e dados** — executável neste pacote: NumPy, XOR, ativações, testes; ampliar levantamento de dados de imagens e textos.
2. **Visão e linguagem** — CNN própria, MLP de imagens, LSTM, Transformer, medição de tempo e curvas.
3. **Transferência, avaliação e ética** — três estratégias, embeddings, dois frameworks, interpretação, viés, Model Card.
4. **Entrega final** — integrar demonstração de imagem + texto + complementos, testes, gráficos, relatório técnico 8–12 páginas, Git e defesa.

## Regras de implementação
- `main.py` apenas chama módulos.
- MLP/perceptron exclusivamente NumPy; scikit-learn somente separação e métricas, caso usado.
- Ao menos um modelo equivalente em TensorFlow/Keras **e** PyTorch.
- Pré-treinados somente no item 3.4; registrar nome/origem/licença.
- Sem APIs externas de modelos e sem AutoML no núcleo.
- Commits Git de todos os integrantes.
- Pesos exportados ou scripts para regeneração.
- Uso de IA auxiliar deve ser declarado no relatório, e todos devem explicar o código na defesa.

## Estrutura do relatório técnico de 8 a 12 páginas
1. Introdução, objetivo e escopo ético.
2. Dados, licenças, divisão e processamento.
3. Ementa 3.1: retropropagação, XOR e funções de ativação.
4. Ementa 3.2: CNN × MLP, arquitetura, augmentation e resultados.
5. Ementa 3.3: LSTM × Transformer e pré-processamento do texto.
6. Ementa 3.4: estratégias de fine-tuning, embeddings, TF × Torch e exportação.
7. Ementa 3.5: métricas, curvas, interpretação, erros e viés.
8. LGPD, Model Card e limites de aplicação.
9. Estudo de caso estilo ENADE: 50 unidades/200 mil exames/ano, dataset shift, custo, desempenho, interpretabilidade e responsabilidade.
10. Conclusões, divisão de tarefas e declaração de uso de IA.

## Defesa (20 minutos)
- 5 min: inferência ao vivo com **imagem nova e texto novo**, mais duas complementares.
- 7 min: decisões técnicas, comparações, ética e estudo de caso.
- 8 min: perguntas individuais (todos devem saber modificar código e explicar gradientes).

## Acompanhamento
- Etapa 1: implementada; rodar comandos para gerar métricas reais.
- Etapas 2, 3 e 4: pendentes.

# Relatório técnico — modelo para completar com dados reais

## 1. Tema e objetivo
Sistema didático de apoio à triagem de unidade fictícia: sinais vitais sintéticos, radiografias públicas PneumoniaMNIST e relatos sintéticos em português. O objetivo não é diagnosticar.

## 2. Dados
Sinais vitais com 2.400 exemplos 100% artificiais. PneumoniaMNIST baixado de MedMNIST/Zenodo, splits oficiais. Relatos de 1.500 frases sintéticas, com divisão 1.050/225/225. Classes didáticas baixa, moderada e alta. Limitações de templates e risco de vazamento semântico.

## 3. Arquiteturas
Perceptron e MLP em NumPy com backprop; comparação sigmoide/tanh/ReLU e XOR. CNN conv16/pool/conv32/pool/densa32/dropout/sigmoide em TensorFlow e PyTorch. LSTM e Transformer compacto de atenção multi-cabeças. MobileNetV2 (alpha 0.35) do zero, congelada e fine-tuning. Embeddings SVD a partir de TF-IDF e similaridade de cosseno.

## 4. Resultados a preencher APÓS treinos
Inserir de `experimentos/*.json`: acurácia, recall de pneumonia, F1 macro, AUC, matriz de confusão, tempo, nº de parâmetros, intervalos/limiar. Compare também linhas de código e curvas de treinamento. NÃO usar resultados de capturas anteriores como resultados desta versão nova sem reproduzir.

## 5. Interpretação e análise de erros
Inserir figura Grad-CAM, mapear filtros, registrar exemplos errados e termos relevantes nas previsões do texto. AUC e recall não garantem segurança clínica. Avaliar distribuição das classes e eventual mudança de domínio.

## 6. Viés e LGPD
Não há pacientes reais; não inferir equidade clínica. Se houver metadados de faixas etárias fictícias, medir desempenho por faixa; o conjunto de radiografias pode não conter idade. Falsos negativos de pneumonia são especialmente críticos. Preservar privacidade, consentimento/base legal, minimização, controle de acesso e revisão humana.

## 7. Duas funcionalidades complementares
Alerta de baixa confiança para revisão humana e painel de estatísticas de dados sintéticos. O usuário nunca recebe uma recomendação clínica automática.

## 8. Estudo de caso estilo ENADE
Hospital quer usar o modelo em 50 unidades com 200 mil exames anuais e populações diferentes. Comparar custo e necessidade de dados de CNN do zero versus transferência; discutir desequilíbrio de classes, dataset shift, recall/precisão e priorizar validação multicêntrica, recalibração e supervisão humana. Nunca implementar diretamente sem avaliação clínica e governança.

## 9. Autoria e ferramentas
Declarar uso do ChatGPT na organização e geração de código, validação de programação, fontes de dados e pré-treinados. Cada integrante deve revisar, testar, registrar commits e saber defender cada função.

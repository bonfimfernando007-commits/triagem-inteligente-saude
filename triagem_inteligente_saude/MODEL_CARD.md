# Model Card — Triagem Inteligente em Saúde (experimental)

**Propósito**: demonstrar conceitos de aprendizado profundo para fins acadêmicos. **Não é dispositivo médico, diagnóstico ou protocolo clínico.**

**Dados**: sinais vitais fictícios, relatos sintéticos de templates e radiografias de banco público PneumoniaMNIST (origem e licença devem ser verificadas).

**Arquiteturas**: MLP NumPy, CNN TensorFlow/PyTorch, LSTM, Transformer pequeno, MobileNetV2 com transferência, embeddings TF-IDF/SVD.

**Usuários pretendidos**: turma e professor em ambiente de demonstração; não profissionais usando pacientes.

**Limitações**: distribuição artificial, possíveis templates repetidos, risco de vazamento semântico, dataset shift, ausência de validação clínica, metadados demográficos limitados, variabilidade de treinamento e possíveis falhas da exportação.

**Mitigações**: exemplos sintéticos, revisão humana para baixa confiança, matriz de confusão, recall de pneumonia, gráficos e discussão explícita de falsos negativos e viés.

**Responsabilidade**: não utilizar para decisões de saúde e não processar registros pessoais reais.

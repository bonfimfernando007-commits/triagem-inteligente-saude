# Dados

- `pneumoniamnist.npz`: baixar do projeto MedMNIST / registro Zenodo correspondente; arquivo não incluído no ZIP para evitar redistribuição sem licença verificada. Formato 28×28, rótulos 0/1. São usadas as divisões oficiais do arquivo.
- `relatos_sinteticos.csv`: gerado pelo programa (`python main.py --acao textos`); no mínimo 1.500 relatos artificiais de modelos de frase. **Prioridades NÃO clínicas**.
- Sinais vitais: gerados pelo código NumPy original, sem dados pessoais.

As bases de treino, validação e teste nunca devem ser misturadas. Os relatos gerados de templates são intencionalmente simples e exigem testes adicionais com frases novas antes de alegar generalização.

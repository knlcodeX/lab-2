# LAB P1-02: Construindo o Transformer Encoder "From Scratch"

Implementação da passagem direta (Forward Pass) de um bloco Encoder completo da arquitetura Transformer, utilizando apenas `numpy` e `pandas`.

## Instruções de Execução
1. Instale as dependências do projeto:
   `pip install numpy pandas`

2. Execute o script principal:
   `python encoder.py`

## Estrutura e Fluxo
O código simula a entrada de uma frase, converte para IDs através de um vocabulário e cria os embeddings. O tensor passa por um loop de 6 camadas idênticas, aplicando:
1. Scaled Dot-Product Attention
2. Add & Norm (Conexão Residual + Layer Normalization)
3. Feed-Forward Network (FFN)
4. Add & Norm 

A saída final é a Matriz Z, preservando as dimensões originais de entrada `(Batch_size, Sequence_Length, d_model)`.

## Nota de Crédito
Foi Usado Gemini para estudo da teoria, entendimento das bibliotecas e de como construir o script.
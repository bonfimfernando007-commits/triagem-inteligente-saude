"""Menu único do trabalho: comandos sem tocar no código-fonte."""
import argparse
import json

def main():
    a=argparse.ArgumentParser(description='Triagem Inteligente em Saúde — experimental')
    a.add_argument('--acao',required=True,choices=['xor','etapa1','imagens','textos','finetuning','pytorch','embeddings','demonstracao','inferencia','testes'])
    a.add_argument('--texto',default='Estou com febre persistente e cansaço')
    a.add_argument('--indice',type=int,default=0,help='Índice da radiografia de teste')
    args=a.parse_args();op=args.acao
    if op=='testes':
        import pytest
        raise SystemExit(pytest.main(['-q','testes']))
    if op in ('xor','etapa1'):
        from treino.etapa1 import experimento_xor,experimento_sinais
        resultado=experimento_xor() if op=='xor' else experimento_sinais()
    elif op=='imagens':
        from treino.etapa2_imagens import executar
        resultado=executar()
    elif op=='textos':
        from treino.etapa2_textos import executar
        resultado=executar()
    elif op=='finetuning':
        from treino.etapa3_finetuning import executar
        resultado=executar()
    elif op=='pytorch':
        from treino.etapa3_pytorch import executar
        resultado=executar()
    elif op=='embeddings':
        from treino.etapa3_embeddings import executar
        resultado=executar()
    elif op=='inferencia':
        from dominio.inferencia import inferir_texto,inferir_imagem_indice,palavras_influentes
        resultado={'imagem':inferir_imagem_indice(args.indice),'texto':inferir_texto(args.texto),'palavras_influentes':palavras_influentes(args.texto)}
    else:
        from dados.textos import gerar
        from dominio.complementares import painel,revisao_humana
        from modelos.embeddings import Buscador
        dados=gerar();busca=Buscador().ajustar([d['texto'] for d in dados])
        resultado={'painel':painel(dados),'alerta_exemplo':revisao_humana([.34,.33,.33]),'relatos_semelhantes':busca.consultar('Tenho febre e tosse há dias')}
    print(json.dumps(resultado,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else float(x)))
if __name__=='__main__':main()

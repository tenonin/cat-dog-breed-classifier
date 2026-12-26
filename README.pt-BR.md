# Classificador de raças de cães e gatos

[English](README.md)

Aplicação web em Flask que recebe a foto de um gato ou cachorro e devolve a raça mais provável, a confiança do modelo e a cor predominante do animal.

![Formulário com campo de arquivo, escolha entre gato e cachorro e botão de envio](docs/upload.png)

## Como funciona

1. A pessoa envia um JPEG e informa se o animal é um gato ou um cachorro.
2. **Raça:** a imagem é redimensionada para 244×244 e passa por um modelo VGG em TorchScript, um para cada espécie. O de cães tem 120 classes e o de gatos tem 8. Abaixo de 60% de confiança, a resposta aparece como possibilidade ("could be a…").
3. **Cor:** o `rembg` remove o fundo, o `colorthief` encontra a cor dominante e a aplicação escolhe a mais próxima entre 880 cores com nome, pela distância no espaço CIELAB.

| Arquivo | Função |
| --- | --- |
| `main.py` | Rotas do Flask |
| `modules/breedDetection.py` | Carregamento dos modelos e previsão da raça |
| `modules/colorDetection.py` | Remoção do fundo, cor dominante e nome da cor |
| `templates/` | Páginas de envio e de resultado |

## Como rodar

Os pesos treinados não estão neste repositório. São necessários dois arquivos TorchScript com as saídas na ordem das classes de `modules/breedDetection.py`:

```
models/vgg_cat.pth
models/vgg_dog.pth
```

Com Python 3.10:

```bash
mkdir -p static/images models   # depois copie os dois arquivos de pesos para models/
pip install -r requirements.txt
python main.py
```

Abra http://localhost:5000. Na primeira análise de cor, o modelo do `rembg` é baixado (cerca de 176 MB).

Com Docker, depois de criar as mesmas pastas:

```bash
docker build -t breed-classifier .
docker run -p 5000:5000 breed-classifier
```

## Rotas

| Rota | Descrição |
| --- | --- |
| `GET /` | Formulário de envio |
| `POST /result` | Campos `image` (JPEG) e `animal` (`cat` ou `dog`). Devolve a página de resultado |
| `GET /color?filename=<nome>` | Cor dominante, em JSON, de uma imagem que já está em `static/images` |

## Limitações conhecidas

- A pessoa precisa escolher a espécie. A aplicação não a detecta.
- O fundo removido é salvo em preto no JPEG, então a cor pode sair escura demais quando o animal ocupa pouco da foto.
- A rota `/color` substitui a imagem salva pela versão sem fundo.

## Feito com

Python, PyTorch, Flask, OpenCV, rembg, scikit-image e Docker.

Por [Lucas Andrade Tenório](https://tenonin.github.io/?lang=pt).

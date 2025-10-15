# **TCC - Identificação de Escritores a partir de Texto Manuscrito**

Este projeto visa identificar escritores a partir de textos manuscritos, utilizando técnicas de processamento de imagem e aprendizado de máquina. O foco é utilizar grafos para representar os contornos da escrita e aplicar **ensemble learning** (combinação de múltiplos modelos) para realizar a classificação.

## **Tecnologias e Bibliotecas Usadas**

- Python 3.x
- **OpenCV**: Para o processamento de imagens (como conversão para escala de cinza, binarização, correção de inclinação, etc.).
- **Scikit-learn**: Para a implementação de modelos de aprendizado de máquina (como Random Forest, AdaBoost, SVM).
- **Scikit-image**: Para a segmentação e processamento de imagens.
- **Matplotlib**: Para visualização dos resultados.
- **NetworkX**: Para a criação e análise de grafos.

## **Estrutura do Projeto**

```
seu_projeto/
├── src/
│   ├── classifier.py         # Contém a classe do classificador com Random Forest, AdaBoost e Stacking
│   ├── preprocessing.py      # Contém funções de pré-processamento de imagens
│   ├── segmentation.py       # Contém funções para segmentação de linhas, palavras e caracteres
│   └── graph_creation.py     # Contém funções para criação de grafos a partir das imagens
├── images/                   # Pasta com as imagens de entrada (CF00001_01.bmp, CF00001_02.bmp, CF00001_03.bmp, etc.)
├── segmentacao/              # Pasta para salvar as imagens segmentadas
├── venv/                     # Ambiente virtual (não comite no repositório)
├── requirements.txt          # Dependências do projeto
├── main.py                   # Arquivo principal para rodar o projeto
└── README.md                 # Este arquivo
```

## **Pré-Requisitos**

Antes de rodar o projeto, você precisa garantir que todas as dependências estão instaladas. Siga os passos abaixo para configurar o ambiente.

### **1. Criar um Ambiente Virtual**

Crie um ambiente virtual para isolar as dependências do projeto:

```bash
python3 -m venv venv
```

Ative o ambiente virtual:

- **Linux/macOS**:

  ```bash
  source venv/bin/activate
  ```

- **Windows**:

  ```bash
  venv\Scripts\activate
  ```

### **2. Instalar Dependências**

Após ativar o ambiente virtual, instale as dependências listadas no `requirements.txt`:

```bash
pip install -r requirements.txt
```

### **3. Executar o Código**

Execute o código com o comando abaixo:

```bash
python main.py
```

Isso irá processar as imagens na pasta `images/`, realizar a segmentação, gerar os grafos e calcular a acurácia dos modelos de aprendizado de máquina (Random Forest, AdaBoost e Stacking).

### **4. Estrutura dos Arquivos de Imagem**

A pasta `images/` deve conter arquivos de imagem no formato **BMP**. O formato esperado dos nomes das imagens é como no exemplo:

- **CF00001_01.bmp**
- **CF00001_02.bmp**
- **CF00001_03.bmp**
- **CF00597_01.bmp**
- **CF00597_02.bmp**
- **CF00597_03.bmp**

Onde:

- **01** e **02** são usados para **treinamento**.
- **03** é usado para **teste**.

### **5. Visualização e Resultados**

O código salva as imagens segmentadas e os gráficos gerados nas pastas:

- **segmentacao/lines/**: Imagens com as linhas segmentadas.
- **segmentacao/words/**: Imagens com as palavras segmentadas.
- **segmentacao/graphs/**: Imagens com os grafos criados a partir dos contornos das palavras.

Além disso, a acurácia de cada modelo será exibida no terminal após a execução.

## **Licença**

Este projeto está licenciado sob a **MIT License**.

---

### Explicação dos Conteúdos:

- **Estrutura do Projeto**: Descreve como o projeto está organizado, incluindo o que cada pasta e arquivo faz.
- **Pré-Requisitos**: Passos necessários para preparar o ambiente, incluindo como criar o ambiente virtual, instalar dependências e rodar o código.
- **Estrutura dos Arquivos de Imagem**: Explica o formato e a organização das imagens que o projeto usa.
- **Visualização e Resultados**: Descreve onde encontrar os resultados, como as imagens segmentadas e os gráficos.

### Como Personalizar

- **Dependências**: Se você adicionar mais pacotes ao seu projeto, adicione-os ao `requirements.txt`.
- **Caminho das Imagens**: Se precisar mudar o caminho das imagens, ajuste o código para buscar no diretório correto.

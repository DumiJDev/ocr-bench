# ocr-bench

O mesmo serviço de OCR em Java (JVM 27 sem o compilador C2, JVM 27 com C2 e nativo com GraalVM), Rust e Go, medido lado a lado. A pergunta: com Java bem
afinado, quanta distância sobra para Rust e Go em latência, débito e memória?

O serviço recebe uma página PNG em `POST /ocr` e devolve as linhas de texto com posição e confiança em JSON.

## Resultados

Medidos em 28 e 29/12/2026 numa VPS partilhada (AMD EPYC, serviço em 4 CPUs). Mediana de 5 rondas, 75 medições, 0 erros.
Relatório completo, com os intervalos: [results/20261228-232516/report.md](results/20261228-232516/report.md).

| variante | páginas/s, 1 / 4 / 8 clientes | p50 / p95 com 4 clientes, ms | código próprio com 4 clientes, ms | memória em repouso / pico com 4 clientes, MB |
|---|---|---|---|---|
| Rust | 1,27 / 3,95 / 4,24 | 623 / 3204 | 32,9 | 20 / 594 |
| Go | 1,25 / 4,03 / 4,47 | 660 / 2988 | 43,9 | 21 / 640 |
| Java 27 com C2 | 1,20 / 3,75 / 4,31 | 652 / 2854 | 47,4 | 45 / 674 |
| Java nativo | 1,13 / 3,40 / 4,21 | 743 / 3620 | 58,3 | 24 / 552 |
| Java 27 sem C2 | 1,13 / 3,48 / 3,93 | 696 / 3476 | 115,2 | 42 / 568 |

- **Na página inteira há empate:** em páginas/s, p50 e p95, os intervalos das cinco variantes tocam-se. O modelo ocupa quase todo o tempo e é igual para todas.
- **No código próprio, o Rust é o mais rápido.** Com 4 clientes, o Go leva cerca de 1,3 vezes o tempo do Rust, o Java com C2 1,4, o Java nativo 1,8 e o Java sem C2 3,5.
- **Tirar o C2 não compensa:** o código próprio demora mais do dobro, e a memória em repouso é quase a mesma.
- **A JVM ocupa em repouso cerca de 25 MB a mais** do que Rust e Go. O Java nativo fica ao nível deles.
- O hipervisor ficou com cerca de 1 dos 6 CPUs durante a medição, por isso diferenças pequenas não significam nada.

### Arranque

Medido à parte, no mesmo servidor, com 14 arranques de cada variante intercalados, até a porta aceitar ligações:

| | Rust | Java nativo | Go | Java 27 sem C2 | Java 27 com C2 |
|---|---|---|---|---|---|
| mediana, ms | 692 | 721 | 722 | 1012 | 1524 |
| metade central, ms | 443–789 | 574–869 | 459–961 | 864–1256 | 1134–1600 |

Abrir os dois modelos é a maior parte em todas. As duas JVM usam a cache AOT do Java 27, mas a que tem C2 só a aproveita em parte: a JVM desliga
o resto quando há um módulo *incubator*, que é o caso da Vector API.

## O que isto diz sobre benchmarks de Java, e o que não diz

Este projeto nasceu de uma suspeita: que muitos benchmarks mostram o Java pior do que ele é. Não foram analisados benchmarks de outros, por isso
isto não prova que sejam enviesados. O que se viu aqui é como é fácil enganar-se, para qualquer dos lados:

- **Um defeito escondido muda a conclusão.** O C2 do Java 27 deixava objetos num ciclo da Vector API. As respostas estavam certas e nada avisava, mas a leitura
  do texto levava 42 ms em vez de 6. Antes de o encontrarmos, o Java parecia mais rápido sem o C2.
- **A configuração conta tanto como a linguagem.** Sem o C2, o mesmo serviço gasta mais do dobro do tempo no código próprio.
- **Afinar só um lado também engana.** Depois de afinar o Java, uma segunda volta cortou para metade o tempo dos recortes em Go. Um benchmark que
  parasse antes disso favorecia o Java.
- **A máquina mente.** Nesta VPS o hipervisor fica com cerca de 1 dos 6 CPUs sem o declarar. Sem repetir e sem mostrar a dispersão, qualquer ordem
  de chegada parecia um resultado.
- **O que se mede decide quem ganha.** Aqui quase todo o tempo é do ONNX Runtime, igual para todos. O empate na página inteira vale para serviços
  assim, que são muitos, e não para código em que a linguagem faz o trabalho todo. Para isso, veja-se a coluna do código próprio.

Se encontrar uma forma de melhorar qualquer das variantes, abra um *issue* ou um *pull request*. [docs/tuning.md](docs/tuning.md) diz o que já foi tentado.

## O que é comparado

O modelo é o [Indra OCR](https://huggingface.co/datalab-to/indra-ocr). Não é um LLM: são dois modelos ONNX pequenos, um que
encontra as linhas e outro que as lê. As cinco variantes chamam a **mesma** biblioteca, o ONNX Runtime 1.32.0, com as mesmas
opções. Essa parte é a maior fatia do tempo e é igual para todos, por isso o relatório separa duas coisas:

- **a página inteira**, que é o que um utilizador sente;
- **só o código próprio** (PNG, redimensionar, recortar, ler o CTC, JSON), que é onde as linguagens se distinguem. O HTTP não entra
  aqui, só na página inteira.

| Variante Java | JVM | Compiladores | Ciclos quentes |
|---|---|---|---|
| `java-jvm` | Corretto 27 | só C1 | `java/src/c1`: inteiros, 8 píxeis por `long`, sem Vector API |
| `java-jvm-c2` | Corretto 27 | C1 e C2 | `java/src/vector`: Vector API |
| `java-native` | Oracle GraalVM 25 (não há versão 27) | tudo compilado antes, com PGO | `java/src/vector` |

O resto do código Java é o mesmo nas três.

| | Java | Rust | Go |
|---|---|---|---|
| HTTP | `HttpServer` do JDK, threads virtuais | axum, tokio de uma thread | `net/http` |
| Chamadas ao ONNX Runtime | FFM (`java.lang.foreign`), uma só assinatura | FFI | cgo |
| Instruções vetoriais | Vector API (módulo *incubator*), exceto em `java-jvm` | autovetorização e `std::arch` | `simd/archsimd` (`GOEXPERIMENT=simd`) |
| Descompressão do PNG | própria; zlib do JDK em `java-jvm` | crate `fdeflate` | própria (o mesmo algoritmo) |
| Memória das páginas e tensores | fora do heap | fora do heap | fora do heap |
| PGO com o corpus | só na variante nativa | sim | sim |

Sem Spring Boot nem Javalin: o trabalho HTTP é mínimo, e um framework só acrescentaria arranque e memória ao Java.

## Regras para ser justo

- Mesmo algoritmo em todos, e uma ideia que ajudou uma variante foi levada às outras ([docs/tuning.md](docs/tuning.md)). A exceção é
  `java-jvm`: sem C2 não há vetores, por isso os seus ciclos chegam aos mesmos píxeis com aritmética inteira.
- As respostas são verificadas antes de medir: 32 páginas, 898 linhas, contra a implementação de referência em Python. Uma
  variante com uma resposta diferente não é medida.
- Mesmos CPUs, mesma memória, 4 workers, 1 thread do ONNX Runtime por página, CPU de destino x86-64-v3.
- Medem-se passagens inteiras pelo corpus, por isso todas as variantes são cronometradas nas mesmas páginas.
- Uma variante de cada vez, em ordem que roda a cada ronda. Diferenças menores do que a dispersão contam como empate.

## Limites

- A medição corre numa máquina virtual partilhada de 6 CPUs, com outras aplicações ligadas. O relatório mostra quanto CPU foi usado por outros
  processos e quanto o hipervisor deu a outros clientes.
- O corpus é sintético (`tools/make_corpus.py`): não mede a qualidade do OCR em documentos reais.
- O pipeline é uma parte do Indra OCR: deteta e lê linhas. Não faz rotação, tabelas nem ordem de leitura por colunas.
- O perfil do PGO vem do mesmo corpus que é medido, em todas as variantes que o usam.
- A Vector API do Java e o `simd` do Go são experimentais e podem mudar.

## Correr

Precisa de Linux x86-64 com AVX2 e cgroups v2, Docker, Python 3, curl e [uv](https://docs.astral.sh/uv/). As páginas de teste usam os tipos de
letra DejaVu (`fonts-dejavu-core` e `fonts-dejavu-extra`). Os testes Java precisam também de Maven e gcc; o JDK 27 vem da imagem do Corretto.

```sh
tools/fetch_ort.sh; tools/fetch_crates.sh; tools/fetch_graalvm.sh   # dependências, com checksum
uvx hf download datalab-to/indra-ocr --revision a04fa100e778192aa54d040a983983c6d3ee4ce5   # modelos; diz a pasta no fim
uv run tools/make_corpus.py                                         # páginas de teste
uv run tools/golden.py --models <pasta com det.onnx, rec.onnx e meta.json>
tools/test.sh                                                       # testes unitários das três linguagens
for v in java-jvm java-native rust go loadgen; do docker build -f docker/$v.Dockerfile -t ocr-bench/$v .; done
                                                                    # java-jvm-c2: ver o início de docker/java-jvm.Dockerfile
tools/check.sh java-jvm java-native rust go                         # respostas iguais à referência
python3 bench/run.py                                                # cerca de uma hora, com a máquina parada; --loadgen-cpus se tiver menos de 16 CPUs
python3 bench/report.py results/<data>
```

Numa máquina sem Docker: `tools/export.sh` tira os serviços das imagens e `bench/run.py --bare dist` mede-os.

`tools/pgo.sh` grava perfis novos e `tools/own.sh` mede só o código próprio, sem os modelos. A pasta dos modelos é procurada na
cache do Hugging Face (revisão `a04fa100e778192aa54d040a983983c6d3ee4ce5`); `MODELS=<pasta>` indica outra.

## Licenças e telemetria

- O código deste repositório tem a licença [MIT](LICENSE). Ela não cobre o que ele descarrega: modelos, ONNX Runtime, JDK e GraalVM têm as suas.
- Os pesos do Indra OCR têm uma licença OpenRAIL-M modificada: livres para investigação e uso pessoal, **com restrições ao uso
  comercial**. Leia-a antes de usar isto num produto. Os pesos nunca são copiados para as imagens nem para este repositório.
- O Oracle GraalVM usa a licença GFTC.
- A compilação oficial do ONNX Runtime 1.32.0 envia telemetria por omissão. Aqui está desligada (`ORT_DISABLE_TELEMETRY=1`), e as
  medições correm numa rede sem saída.

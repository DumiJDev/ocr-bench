# O que foi tentado para afinar

Uma ideia só ficou quando ajudou, e o que ajudou uma linguagem foi levado às outras. Todas as mudanças passaram pelos testes
unitários e pela comparação com a referência (32 páginas, 898 linhas).

Tempos do código próprio em ms por página (o melhor de muitas repetições, `tools/own.sh`), em duas páginas densas: limpa / com
ruído. A máquina não estava parada, por isso servem para ver ordens de grandeza, não diferenças pequenas.

## Núcleos vetoriais e descompressor

| | PNG | entrada do detetor | recortes | leitura CTC |
|---|---|---|---|---|
| Java JVM, antes | 5,8 / 30,3 | 4,2 / 4,8 | 18,0 / 18,9 | 31,7 / 25,8 |
| Java JVM, depois | 2,5 / 11,0 | 0,9 / 1,1 | 5,0 / 5,6 | 1,3 / 1,5 |
| Go, antes | 6,1 / 21,5 | 5,0 / 6,1 | 27,7 / 21,8 | 93,8 / 98,2 |
| Go, depois | 2,8 / 10,8 | 1,2 / 1,4 | 6,9 / 7,5 | 0,7 / 0,7 |
| Rust, depois (PNG ainda sem a soma de verificação) | 1,4 / 5,3 | 0,6 / 0,6 | 3,6 / 3,3 | 1,2 / 1,2 |

Não há números "antes" do Rust: a primeira medição dele já tinha os núcleos novos. Parte da diferença entre "antes" e "depois" é a
máquina, que estava mais ocupada na primeira medição.

- **Softmax:** `exp` por polinómio, 8 valores de cada vez, em vez de uma chamada por classe. Foi o maior ganho, em Java e em Go.
- **Redimensionar:** colunas somadas com quatro pesos fixos por píxel. A primeira versão de Java e Rust usava a instrução *gather*.
  Ler os quatro vizinhos de uma vez e somá-los, como o Go já fazia, é mais rápido também nesses dois (Rust: de 4,8 para 3,2 ms).
- **PNG:** descompressor próprio em Java e Go, que sabe o tamanho final e lê 64 bits de cada vez. O Rust já tinha um equivalente
  na crate `png`, que por omissão salta a soma de verificação dos píxeis; está ligada, como nos outros dois.
- **Histograma** do recorte em quatro tabelas, em todas.

## Segunda volta em Rust e Go

Feita depois da primeira medição completa, para que a comparação com o Java não ganhasse por falta de afinação dos outros. No servidor, o melhor de
três (Rust) e seis (Go) execuções intercaladas com a versão anterior, em ms, página limpa / com ruído:

| | PNG | entrada do detetor | recortes | leitura CTC |
|---|---|---|---|---|
| Go, antes | 5,3 / 16,5 | 2,6 / 2,4 | 14,4 / 13,3 | 1,0 / 1,1 |
| Go, depois | 2,8 / 14,4 | 1,4 / 1,4 | 7,3 / 7,6 | 1,0 / 1,0 |
| Rust, antes | 2,2 / 8,8 | 1,2 / 1,4 | 7,1 / 6,0 | 1,7 / 1,7 |
| Rust, depois | 1,8 / 9,9 | 1,1 / 1,1 | 4,9 / 5,1 | 1,0 / 0,9 |

- **Várias linhas de origem de uma vez** (Rust, Go): a linha acumulada é lida e escrita uma vez por cada três ou quatro linhas, e não por cada uma.
- **Oito píxeis de saída por volta** em vez de quatro nas somas das colunas (Rust, Go), com os pesos já na ordem em que são usados.
- **Ponteiros nos núcleos do Go:** cada `s[x:]` dentro de um ciclo gera cerca de dez instruções à volta da que faz o trabalho. Os limites são
  verificados uma vez, antes do ciclo. Foi a maior parte do ganho nos recortes.
- **Adler-32 e filtro "Up" com vetores no Go.** A biblioteca padrão faz o Adler-32 byte a byte.
- **PNG de uma vez no Rust:** o tamanho é conhecido, por isso os dados saem logo para o sítio certo com a `fdeflate`, sem a crate `png`. Ganha na
  página limpa e não na página com ruído. Passou também a recusar os mesmos ficheiros estragados que Java e Go recusam.
- **Softmax do Rust** escrito com intrínsecos, como o do Go: a versão que o compilador vetorizava sozinho era mais lenta.
- **Só a margem do tensor é limpa** (todas as linguagens), em vez do tensor inteiro, que é logo reescrito.

No Java, juntar as linhas de origem duas a duas não deu diferença acima do ruído. Não ficou.

## Java 27 sem o C2

Medido no servidor (AMD EPYC, mais lento do que a máquina da tabela anterior), com o Corretto 27.0.1, pelo mesmo método:

| | PNG | entrada do detetor | recortes | leitura CTC |
|---|---|---|---|---|
| C2, Vector API | 4,0 / 16,6 | 2,9 / 2,4 | 13,4 / 10,6 | 12,3 / 7,1 (com o defeito descrito abaixo) |
| C1, primeira versão escalar | 12,2 / 42,2 | 10,3 / 10,5 | 51,8 / 49,4 | 19,1 / 19,5 |
| C1, versão final | 9,3 / 20,1 | 7,8 / 8,7 | 34,8 / 39,7 | 8,0 / 7,7 |

Só tirar o C2 não serve: sem ele, cada operação da Vector API cria objetos, e a medição não chegou a acabar uma página em 60 s. Os ciclos
foram reescritos para um compilador que traduz quase linha a linha:

- **Oito píxeis por `long`:** cada metade de 32 bits soma um píxel vezes um peso de 24 bits. 0,45 ns por píxel, contra 1,65 com `float`.
- **Somas acumuladas em vez de pesos:** a média de um píxel de saída é a diferença entre dois pontos da soma da linha, e o ponto onde uma
  acaba é aquele onde a seguinte começa. Os recortes passaram de 52 para 36 ms, com a mudança do ponto seguinte.
- **Sem `Math.floor`, `ceil` e `rint`** nos ciclos: o C1 não tem instruções para eles e chama código Java lento. Uma conversão para `int` chega.
- **`exp` por tabela e sem ramos:** o ramo que saltava as classes improváveis falhava a previsão. De 19 para 9 ms.
- **zlib do JDK em vez do descompressor próprio:** é código nativo e não depende do compilador da JVM. A página com ruído passou de 42 para 21 ms.

Os píxeis são exatamente os mesmos das outras versões, verificados pelos mesmos testes. A confiança de cada linha tem um erro relativo até 0,1%.

### Memória e arranque da JVM

- Depois de carga, a JVM em si ocupa 33 MB (heap 8, metadados 14, código 5). O resto da memória do processo é do ONNX Runtime e dos tensores, como
  nas outras linguagens. Por isso, afinar o heap quase não muda o pico.
- **Heap de 8 a 64 MB, SerialGC:** 16 recolhas em 72 páginas, 42 ms no total. Um heap de 4 MB poupa 0,4 MB e recolhe mais vezes; não ficou.
- **Cache AOT sem relocação** (`ArchiveRelocationMode=0`): menos 6 MB de memória privada. O preço é o endereço da cache deixar de ser aleatório.
- **Sem o módulo *incubator*** a cache AOT guarda também o grafo de módulos, e a imagem deixa de o incluir.
- **Metadados lidos ao lado dos modelos:** com a mudança anterior, o arranque passou de 200 para cerca de 145 ms (na máquina da primeira tabela).

### O arranque e a cache AOT

A cache AOT guarda as classes já ligadas (quase 2000) e o código gerado para a própria JVM. Não guarda o que o FFM cria: cada assinatura C usada pela
primeira vez obriga o JDK a gerar classes e um *stub*. O serviço tinha 12 assinaturas, e isso era a maior parte do arranque que não é do ONNX Runtime.

- **Uma só assinatura:** oito inteiros de 64 bits a entrar e um a sair (`Native.java`). Na convenção de chamada do Linux em x86-64, cada
  argumento inteiro ou ponteiro tem um lugar próprio de 64 bits e a função ignora os lugares a mais. De 13 *stubs* para 1, guardado por um
  teste. Só serve para funções sem argumentos de vírgula flutuante.
- **Os dois modelos abertos ao mesmo tempo**, em todas as linguagens: abri-los é a maior parte do arranque de todas.
- **Efeito destas mudanças:** o CPU gasto até aceitar ligações desceu 18% no servidor (1505 para 1235 ms, 8 arranques) e 46% num portátil (995 para
  540 ms, 6 arranques), onde o tempo de relógio passou de 1054 para 661 ms. No servidor o tempo de relógio não mostra diferença: 956 contra 1012 ms em
  14 arranques intercalados, com mais ruído do que ganho.
- **O treino da cache passa pelo mesmo caminho do serviço:** a cache só guarda os *lambdas* que correram no treino.

No serviço completo, com 4 clientes e o defeito do C2 já corrigido, o código próprio leva 115,2 ms sem C2 e 47,4 com C2. A diferença está
quase toda na preparação (57,2 contra 15,8), onde os vetores fazem falta.

## Armadilhas de cada compilador

As respostas estavam certas em todos estes casos. Só a medição os mostrou.

- **`native-image` e *gather*:** a leitura vetorial por índices não vira instruções no Oracle GraalVM 25.0.4. O núcleo levava 40 ns por
  píxel em vez de 0,5, e a preparação da página 1275 ms em vez de 35.
- **`native-image` e `MemorySegment`:** cada leitura de um elemento custa cerca de 35 ns, contra 1 ns na JVM. Inicializar as classes na
  compilação não ajuda. Um `ByteBuffer` sobre a mesma memória custa 1 a 2 ns nas duas, e é o que os ciclos usam agora.
- **C2 do Java 27 e `reinterpretAsInts`:** o C2 deixa um objeto em cada `reinterpretAsInts` e `reinterpretAsFloats`. O Java 25 não o faz com o mesmo
  código. No softmax eram 15 KB de lixo por passo lido, e o GC corria sem parar. `convertShape(REINTERPRET_F2I, …)` faz a mesma
  conta sem alocar. O teste `compiledLoopsLeaveNoGarbage` guarda isto, e os testes Java correm agora no JDK 27.
- **Go e AVX:** o código escalar do Go usa instruções SSE antigas, que ficam muito lentas quando a metade alta dos registos está em uso.
  Limpá-la depois de cada núcleo (`ClearAVXUpperBits`) baixou os recortes de 17 para 7 ms. No softmax, o compilador punha uma dessas instruções
  dentro do ciclo, e o tempo oscilava entre 2 e 32 ms; numa função à parte fica em 0,7 ms.

## Tamanho dos lotes do modelo de leitura

O Indra OCR junta linhas até 40 960 colunas por lote. Num CPU, lotes de 4096 são mais rápidos e usam menos memória. Medido em 2 páginas
com uma thread:

| colunas por lote | tempo | memória a mais |
|---|---|---|
| 40 960 | 3485 ms | 388 MB |
| 5120 | 1932 ms | cerca de 160 MB |
| **4096** (escolhido) | cerca de 1900 ms | cerca de 160 MB |
| 2048 | 1746 ms | cerca de 160 MB |

Aplicado a todas as variantes e à referência. Nenhum texto mudou.

## Erros que a afinação mostrou

- **Ampliar imagens:** o OpenCV usa aritmética inteira de 11 bits e o nosso código usava `float`. Cerca de 1% dos píxeis ficava um
  nível abaixo, e uma das 898 linhas passou a ser lida com `,` em vez de `.`. As três linguagens usam agora a mesma aritmética, e os testes
  exigem os mesmos píxeis.

## O que não resultou ou tem um custo

- **Cache AOT com a Vector API** (`java-jvm-c2`): a JVM desliga a parte da cache que guarda o grafo de módulos quando há um módulo *incubator*. O
  arranque fica mais lento.
- **`max` sem o tratamento de NaN** no `exp` de Java e Rust: sem ganho, retirado.

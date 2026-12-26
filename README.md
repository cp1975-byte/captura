# Captura

Converte capturas do TONEX em ficheiros `.nam`, para as tocares num leitor de Neural Amp Modeler.
*(English below.)*

O programa abre o teu TONEX, desliga os efeitos, passa um sinal de teste por cada som e ensina uma
rede NAM a soar igual. Não lê nem desbloqueia o interior dos ficheiros do TONEX: só ouve o que sai dele.

## O que precisas

- Windows, com o TONEX (VST3) instalado e com licença para os sons que queres converter.
- O sinal de teste oficial do NAM, `input.wav`. Não vem incluído aqui. Descarrega-o a partir da
  [página do NAM](https://neural-amp-modeler.readthedocs.io/en/latest/tutorials/gui.html) e escolhe-o
  no programa quando ele o pedir. Sem ele a conversão funciona, mas o resultado fica menos fiel.
- Uma placa gráfica dedicada com Vulkan torna tudo muito mais rápido. Sem ela, usa o processador.

## Como usar

1. Abre ficheiros `.txp` ou uma pasta com eles, ou larga-os em cima da janela.
2. Escolhe a qualidade e carrega em “Converter”.
3. Abre os ficheiros `.nam` no teu leitor de NAM.

O programa só mostra os ficheiros que abres, não os sons que já estão dentro do TONEX.

Um `.txm` só pode ser lido pelo próprio TONEX: importa-o lá, abre a janela do TONEX a partir do programa,
escolhe o som e grava.

## Limites

- Ecos, reverbs, modulações e estéreo não cabem num ficheiro NAM. O programa avisa quando os ouve.
- Só foi testado num computador, com uma placa NVIDIA.
- Converte apenas sons que tens o direito de usar, e vê as condições de quem os fez antes de partilhares
  o resultado.

## Compilar

Com o [Rust](https://rustup.rs) instalado: `cargo run`. Os testes correm com `cargo test`.

---

## English

Converts TONEX captures to `.nam` files for Neural Amp Modeler players. It hosts your installed TONEX
VST3, turns its effects off, plays a test signal through each sound and trains a standard NAM WaveNet on
the result. It does not read or decrypt the contents of TONEX files.

Open `.txp` files or a folder of them; the app does not list the sounds already inside TONEX. A `.txm`
can only be loaded by TONEX itself: import it there, then record it through the TONEX window the app opens.

You need Windows, a licensed TONEX install, and NAM's official `input.wav` test signal, which is not
included: get it through the
[NAM documentation](https://neural-amp-modeler.readthedocs.io/en/latest/tutorials/gui.html) and pick it in
the app. It works without it, with less accurate results. Training runs on a discrete Vulkan graphics
card, or on the processor if there is none. Tested on one computer only, with an NVIDIA card. The
interface is in Portuguese.

Build with `cargo run`, test with `cargo test`. To convert one preset without a window:
`captura --convert <preset.txp> <folder> <steps>`.

Only convert sounds you have the right to use.

---

MIT license. This is an independent project, not affiliated with or endorsed by IK Multimedia or the
Neural Amp Modeler project. TONEX and other product names belong to their owners.

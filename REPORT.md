# Open Board Scanner: a 3.5 MB model that reads chess diagrams

**29 November 2026, with the BoardNet v6 reader · first published 23 November · follow-up to the
[Mobile Maia offline board recognition study](https://github.com/Dash1971/mobile-maia-research/blob/main/studies/offline-board-recognition-2026-11-13/REPORT.md)**

Two small models turn a photo of a book diagram, or a board on a screen, into
a position. We ran them against three other projects on the same boards.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/report/exact-boards-dark.svg">
  <img src="docs/report/exact-boards-light.svg" alt="Boards read exactly. Book diagrams on pages held back from training: Open Board Scanner 208 of 228, ChessQ Lite V4 161, Fenify 144, Fenshot 80. Clean boards in 33 Lichess piece sets: Open Board Scanner 1,611 of 1,650, Fenshot 1,498, ChessQ Lite V4 1,064, Fenify 930.">
</picture>

## Comparison

| Model | Size | Licence | Book diagrams | Screen piece sets | Time per board | Strongest at |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| **Open Board Scanner** | **3.5 MB** | AGPL-3.0 ¹ | **91%** | **98%** | **7 ms** | Both jobs in one small, fast model. Finds the board and turns it upright itself. |
| [ChessQ Lite V4](https://chessq.org/about) | 41 MB | Noncommercial | 71% | 64% | 460 ms | The best of the other three on books. |
| [Fenify](https://github.com/notnil/fenify) | 127 MB | MIT | 63% | 56% | 270 ms | Open terms on books. |
| [Fenshot](https://github.com/scoriiu/fenshot) | 1.3 MB | MIT | 35% | 91% | 7 ms | Screen boards, at the smallest size and with open terms. |

¹ Trained partly on artwork licensed for noncommercial use; see
[model licence and provenance](MODEL-LICENSE.md).

Book diagrams: 228 scanned diagrams from 33 books, 1818 to 2018, every square
right. Screen piece sets: 1,650 clean boards, 50 in each of 33 Lichess sets.
Time: one board on a Mac CPU with two threads, averaged over all 2,671
boards of the comparison.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/report/size-accuracy-dark.svg">
  <img src="docs/report/size-accuracy-light.svg" alt="Model size against held-back book diagrams read exactly: Open Board Scanner 3.5 MB and 91%, ChessQ Lite V4 41 MB and 71%, Fenify 127 MB and 63%, Fenshot 1.3 MB and 35%.">
</picture>

## Why we built it, and what changed

We decided to try our own model to get round the licensing and size problems
the earlier study found: the accurate model was large and noncommercial, and
the small open ones were not accurate enough.

We could not get the performance we needed without noncommercial piece sets,
so the models are trained partly on them. They are licensed under AGPL-3.0,
and we state plainly what they were trained on
([details](MODEL-LICENSE.md)). What we did achieve is a high level of
performance from a relatively small model.

Since the first version of this page the reader has been trained on seven
times as many real boards: old books from Wikisource and the Internet
Archive, then 36 more books, most of them printed after 1930.

**Inclusion in Mobile Maia is pending while we review the licensing
implications.**

## Read these numbers with care

- **Our model had a head start on the books.** The 228 diagrams are on pages
  it never trained on, but it trained on other pages of the same books. The
  other three had never seen these books.
- **On books nobody had seen, we were ahead by less.** Before it trained on
  them, our previous reader read 764 of 929 plain diagrams from these books;
  ChessQ 681, Fenify 623, Fenshot 303.
- **It had a head start on the screen boards too.** It trained on the artwork
  of all 33 piece sets, though not on these images.
- **Every model got the board already cut out.** Given the part of the page
  round the diagram instead, ours read 206 of 228. ChessQ read 116 with the
  image resized the way the earlier study did it; its own app may prepare
  images differently.
- **The test is small, and its labels began as our own readings.** Every
  board was then checked by eye twice.
- **Diagrams with arrows or other marks drawn on them are still weak.** Ours
  read 10 of the 16 in the test; the others 3 each.
- **Real photos and screenshots are no longer a test.** The 88 photos and 76
  screenshots of the first version of this page have since been trained on.
  Its numbers are in [`results/comparison/`](results/comparison).
- **Three projects from the earlier study were not re-run:** CrispChess, Chess
  Acuity and Chess diagram to FEN. There they read 1, 1 and 6 of 12 photos.

## Where to look

- [Models release](https://github.com/Dash1971/open-board-scanner/releases/tag/models-v3): the two model files, 3.5 MB together.
- [README](README.md): how the models were built and every result.
- [`results/comparison-v3/`](results/comparison-v3): the numbers behind this
  page, by book and piece set.
- [`assets/book_diagrams.json`](assets/book_diagrams.json): the labelled
  book diagrams, with the held-back ones marked. The page images are not
  published.
- [REPRODUCE.md](REPRODUCE.md): every command and seed, and what cannot be
  reproduced without our private photos.
- [`tools/compare_models.py`](tools/compare_models.py): the test itself. The
  other projects' model files are the versions pinned in the earlier study.

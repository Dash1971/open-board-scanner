# Open Board Scanner: a 3.5 MB model that reads chess diagrams

**29 November 2026, with the BoardNet v7 reader · first published 23 November · follow-up to the
[Mobile Maia offline board recognition study](https://github.com/Dash1971/mobile-maia-research/blob/main/studies/offline-board-recognition-2026-11-13/REPORT.md)**

Two small models turn a photo of a book diagram, or a board on a screen, into
a position. We ran them against three other projects on the same boards.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/report/exact-boards-dark.svg">
  <img src="docs/report/exact-boards-light.svg" alt="Boards read exactly, each model given the same cut-out board. Diagrams from 22 books kept out of training: Open Board Scanner 449 of 454, ChessQ Lite V4 418, Fenify 397, Fenshot 246. Diagrams on pages held back from training: Open Board Scanner 916 of 976, ChessQ Lite V4 755, Fenify 611, Fenshot 459. Clean boards in 33 Lichess piece sets: Open Board Scanner 1,626 of 1,650, Fenshot 1,498, ChessQ Lite V4 1,064, Fenify 930.">
</picture>

## Comparison

| Model | Size | Licence | Book diagrams | Screen piece sets | Time per board | Strongest at |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| **Open Board Scanner** | **3.5 MB** | AGPL-3.0 ¹ | **95%** | **99%** | **8 ms** | Both jobs in one small, fast model. Finds the board and turns it upright itself. |
| [ChessQ Lite V4](https://chessq.org/about) | 41 MB | Noncommercial | 82% | 64% | 543 ms | The best of the other three on books. |
| [Fenify](https://github.com/notnil/fenify) | 127 MB | MIT | 70% | 56% | 389 ms | Open terms on books. |
| [Fenshot](https://github.com/scoriiu/fenshot) | 1.3 MB | MIT | 49% | 91% | 9 ms | Screen boards, at the smallest size and with open terms. |

¹ Trained partly on artwork licensed for noncommercial use; see
[model licence and provenance](MODEL-LICENSE.md).

Book diagrams: 1,430 scanned diagrams kept out of training, every square
right: 454 from 22 books no version trained on, and 976 on held-back pages.
Screen piece sets: 1,650 clean boards, 50 in each of 33 Lichess sets.
Time: one board on a Mac CPU with two threads, averaged over all 3,080
boards of the comparison.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/report/size-accuracy-dark.svg">
  <img src="docs/report/size-accuracy-light.svg" alt="Model size against book diagrams kept out of training read exactly: Open Board Scanner 3.5 MB and 95%, ChessQ Lite V4 41 MB and 82%, Fenify 127 MB and 70%, Fenshot 1.3 MB and 49%.">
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

Since the first version of this page the reader has been trained on many
more real boards, 5,315 in all. Added since: old books from Wikisource and the
Internet Archive, then 36 more books, then 105 more books and magazines. It is now
also tested on 22 books that no version trained on.

**Inclusion in Mobile Maia is pending while we review the licensing
implications.**

## Read these numbers with care

- **Our model had a head start on the held-back pages.** The 976 diagrams
  are on pages it never trained on, but it trained on other pages of the
  same books. The other three had never seen these books, as far as we know.
- **On books kept out of training, we were ahead by less.** On the 454 diagrams
  from 22 books kept out of training, ours read 449, the same as our previous
  reader; ChessQ 418, Fenify 397, Fenshot 246. Those books are mostly ordinary modern print, 1978 to 2015.
  They do not show how ours reads an unusual style it has never seen.
- **It had a head start on the screen boards too.** It trained on the artwork
  of all 33 piece sets, though not on these images.
- **Every model got the board already cut out.** Given the part of the page
  round the diagram instead, ours read 450 of 454 and 919 of 976. ChessQ read
  294 and 507 with the image resized the way the earlier study did it; its
  own app may prepare images differently.
- **The labels began as machine readings:** our previous reader's, ChessQ's
  and Fenify's. Every test board was then checked by eye twice. An error all
  three make and both checks missed would count in their favour.
- **Diagrams with arrows or other marks drawn on them are now mostly right.**
  Ours read 79 of the 91 in the marked sets; ChessQ 36, Fenify 22, Fenshot 36.
- **Some styles are still weak:** an 1818 book in red and black ink (no
  model reads more than one of its six), some 19th-century engraved styles, and diagrams that
  print letters for pieces (left out, not measured).
- **Real photos and screenshots are no longer a test.** The 88 photos and 76
  screenshots of the first version of this page have since been trained on.
  Its numbers are in [`results/comparison/`](results/comparison).
- **Three projects from the earlier study were not re-run:** CrispChess, Chess
  Acuity and Chess diagram to FEN. There they read 1, 1 and 6 of 12 photos.

## Where to look

- [Models release](https://github.com/Dash1971/open-board-scanner/releases/tag/models-v4): the two model files, 3.5 MB together.
- [README](README.md): how the models were built and every result.
- [`results/comparison-v4/`](results/comparison-v4): the numbers behind this
  page, by book and piece set.
- [`assets/book_diagrams.json`](assets/book_diagrams.json) and
  [`assets/book_diagrams_2.json`](assets/book_diagrams_2.json): the labelled
  book diagrams, with the held-back ones marked. The page images are not
  published.
- [REPRODUCE.md](REPRODUCE.md): every command and seed, and what cannot be
  reproduced without our private photos.
- [`tools/compare_models.py`](tools/compare_models.py): the test itself. The
  other projects' model files are the versions pinned in the earlier study.

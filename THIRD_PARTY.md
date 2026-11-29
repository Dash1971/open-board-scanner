# Third-party material

The generator renders training images from the artwork and fonts below. None
of these files are stored in this repository. `tools/fetch_assets.py` downloads
them from pinned commits and checks each file against the SHA-256 hash recorded
in [`assets/piece_sets.json`](assets/piece_sets.json),
[`assets/glyph_fonts.json`](assets/glyph_fonts.json) and
[`assets/fonts.json`](assets/fonts.json).

The sample sheet in `docs/samples/` contains renders of these piece sets and
fonts and is distributed under their respective licences.

## Piece sets

Source: [lichess-org/lila](https://github.com/lichess-org/lila) at commit
`1f25f6ae91088627103f1e3b6da76fa78e78ff8d`, directory `public/piece`. Authors
and licences are as stated in that commit's
[COPYING.md](https://github.com/lichess-org/lila/blob/1f25f6ae91088627103f1e3b6da76fa78e78ff8d/COPYING.md).

| Set | Author | Licence |
| --- | --- | --- |
| cburnett | Colin M.L. Burnett | GPL-2.0-or-later |
| merida | Armando Hernandez Marroquin | GPL-2.0-or-later |
| mpchess | Maxime Chupin | GPL-3.0-or-later |
| pirouetti | pirouetti | AGPL-3.0-or-later |
| pixel | therealqtpi | AGPL-3.0-or-later |
| chessnut | Alexis Luengas | Apache-2.0 |
| fantasy | Maurizio Monge | MIT |
| spatial | Maurizio Monge | MIT |
| celtic | Maurizio Monge | MIT |
| rhosgfx | RhosGFX | CC0-1.0 |
| firi | James Faure | CC-BY-4.0 |
| totoy | Kosal Sen | CC-BY-4.0 |
| papercut | Nikolay Anzarov | CC-BY-4.0 |
| kiwen-suwi | neverRare | CC-BY-4.0 |
| shapes | flugsio | CC-BY-SA-4.0 |
| letter | usolando | AGPL-3.0-or-later |

#### Noncommercial sets

The sets below, from the same commit, are licensed for noncommercial use
only. They are marked `"noncommercial": true` in the manifest.

| Set | Author | Licence |
| --- | --- | --- |
| anarcandy | caderek | CC-BY-NC-SA-4.0 |
| caliente | avi | CC-BY-NC-SA-4.0 |
| california | Jerry S. | CC-BY-NC-SA-4.0 |
| cardinal | sadsnake1 | CC-BY-NC-SA-4.0 |
| chessboart | Michał Fudalej / ChessboArt | CC-BY-NC-SA-4.0 |
| cooke | fejfar | CC-BY-NC-SA-4.0 |
| dubrovny | sadsnake1 | CC-BY-NC-SA-4.0 |
| fresca | sadsnake1 | CC-BY-NC-SA-4.0 |
| gioco | sadsnake1 | CC-BY-NC-SA-4.0 |
| horsey | cham, michael1241 | CC-BY-NC-SA-4.0 |
| icpieces | sadsnake1 | CC-BY-NC-SA-4.0 |
| maestro | sadsnake1 | CC-BY-NC-SA-4.0 |
| minimal-warmth | blunder_reign | CC-BY-NC-SA-4.0 |
| staunty | sadsnake1 | CC-BY-NC-SA-4.0 |
| tatiana | sadsnake1 | CC-BY-NC-SA-4.0 |
| xkcd | Randall Munroe | CC-BY-NC-SA-2.5 |
| alpha | Eric Bentzen | "free for personal non commercial use" |

#### Freeware sets

Also from the same commit. Lichess lists these as "freeware", with no licence
text. They are marked `"freeware": true` in the manifest and are left out by
`--sets open`.

| Set | Author | Terms as listed by Lichess |
| --- | --- | --- |
| leipzig | Armando Hernandez Marroquin | "freeware" |
| companion | David L. Brown (Good Companion) | "freeware" |
| chess7 | Style-7 | "freeware" |

Good Companion is the typeface with tall, collared pawns and a boxed cross
on the king that earlier models could not read in two of the books
photographed for testing.

What follows from using them:

- **They are many people's everyday pieces.** staunty, maestro, horsey and
  others are popular on Lichess, and a model that has never seen them reads
  their screenshots badly, so the project's owner chose to train on them.
- **BoardNet from v4 on is trained with them.** Whether trained weights are a
  derivative of the artwork is unsettled. This project does not treat them
  as one, and states the provenance in
  [MODEL-LICENSE.md](MODEL-LICENSE.md) so that others can judge.
- **A model without them can still be trained.** `python -m train.make_crops --sets
  open` draws only from sets that allow commercial use, and
  `boardgen.assets.open_piece_sets()` lists them.
- **Sample images avoid them.** The sample sheet in `docs/samples/` was
  rendered before these sets were added.

#### Sets from other chess programs

| Set | Author | Licence | Source |
| --- | --- | --- | --- |
| governor | the lila authors | AGPL-3.0-or-later | lichess-org/lila, same commit as above |
| kilfiger | James Kilfiger | Public domain, as stated in each file's metadata | [pychess/pychess](https://github.com/pychess/pychess) at `d434d37d35736601cd8c384c8947ad4e06921f8d`, `pieces/` |
| kosal | Kosal Sen | CC-BY-4.0 | PyChess, same commit |
| libra | sadsnake1 | CC-BY-NC-SA-4.0 (noncommercial) | PyChess, same commit |
| book-classic-b | Ben Citak | GPL-2.0 | [lukasmonk/lucaschessR2](https://github.com/lukasmonk/lucaschessR2) at `b3ab7678077d6433e45d85f55acac2102e13e82e`, `Resources/Pieces/` |
| book-diagram-b | Ben Citak | GPL-2.0 | Lucas Chess, same commit |
| book-strategie-b | Ben Citak | GPL-2.0 | Lucas Chess, same commit |
| kaneo | Kadagaden | CC-BY-4.0 | [luanlv/chess-pieces](https://github.com/luanlv/chess-pieces) at `4152933d2633c67195988631c0af325d4c3935bf` |
| kaneo-midnight | Kadagaden | CC-BY-4.0 | chess-pieces, same commit |

The three Book sets were drawn for Lucas Chess to look like printed
diagrams. Book Classic follows the same design as Good Companion, which
gives `--sets open` an openly licensed version of that typeface.

Sets in these programs with no stated terms, or that copy artwork already
listed here, were left out.

Source: [GNOME/gnome-chess](https://github.com/GNOME/gnome-chess) at commit
`de63bdec5cf9f0770890086262e6a127d5c4a619`, directory `data/pieces`.

| Set | Author | Licence |
| --- | --- | --- |
| gnome-simple | W3C SVG working group, via GNOME Chess | W3C Software Notice and License, as stated in the set's `COPYING.html` |
| gnome-fancy | GNOME Chess contributors | GPL-3.0-or-later, the repository's licence; the set has no separate notice |

### Pieces drawn from fonts

These sets are drawn from the chess characters of a font. Enclosed areas of
each glyph are filled with white, as a printed diagram shows them.

| Set | Font and source | Author | Licence |
| --- | --- | --- | --- |
| skaknew | `SkakNew-Diagram.otf` from the [skaknew](https://ctan.org/pkg/skaknew) package on CTAN | Ulrich Dirr, after Piet Tutelaers, Torben Hoffmann and Dirk Bächle | LPPL-1.2 |
| dejavu | `DejaVuSans.ttf` as shipped in [matplotlib](https://github.com/matplotlib/matplotlib) at commit `c21a3923e2fa7735af4b9544c79d5fd81dea1dab` | DejaVu fonts team | Bitstream Vera licence, with DejaVu's changes in the public domain |
| noto-symbols2 | `NotoSansSymbols2-Regular.ttf` from google/fonts at the commit listed under Fonts | Google | OFL-1.1 |
| alphadia | `AlphaDia.otf` from the skaknew package on CTAN | Eric Bentzen's Chess Alpha, adapted by Ulrich Dirr | Chess Alpha's terms: free for personal non-commercial use |

CTAN and En Passant are not git repositories, so these files are fetched by
URL and rely on their recorded hashes alone.

#### Fonts from the En Passant collection

The [En Passant chess font page](https://www.enpassant.dk/chess/fonteng.htm)
lists free chess diagram fonts with each author's terms; CTAN's
`fonts/chess/enpassant` holds Type 1 versions of some. None comes with a
licence text. Those marked "freeware" are described that way by their author
or by the page; those marked "non-commercial use" say so in their own notes.
All are left out by `--sets open`.

| Set | File and source | Author | Terms |
| --- | --- | --- | --- |
| chess-adventurer | `AVENFONT.TTF` from www.enpassant.dk/chess/downl/adventur.zip | Armando H. Marroquin | freeware |
| chess-cases | `CASEFONT.TTF` from www.enpassant.dk/chess/downl/cases.zip | Matthieu Leschemelle, redesigned by Armando H. Marroquin | freeware |
| chess-lucena | `LUCEFONT.TTF` from www.enpassant.dk/chess/downl/lucena.zip | Armando H. Marroquin | freeware |
| chess-usual | `TT_USUAL.TTF` from www.enpassant.dk/chess/downl/usual.zip | Armando H. Marroquin, after Chess Regular by Alastair Scott | freeware |
| chess-utrecht | `chess1.ttf` from www.enpassant.dk/chess/downl/chessttf.zip | Hans Bodlaender | freeware |
| smart-regular | `stchess.ttf` from www.enpassant.dk/chess/downl/smart.zip | Christoph Wirth | freeware |
| skak | `SKAK-K6.PFB` from www.enpassant.dk/chess/downl/skak.zip | Egon Madsen | non-commercial use |
| chess-berlin | `chess-berlin-board-fig-raw.pfb` from mirrors.ctan.org/fonts/chess/enpassant/chess-berlin-board-fig-raw.pfb | Eric Bentzen; Type 1 conversion by Ulrike Fischer | non-commercial use |
| chess-mark | `MARKFONT.TTF` from www.enpassant.dk/chess/downl/chesmark.zip | Armando H. Marroquin | freeware |
| chess-maya | `MAYAFONT.TTF` from www.enpassant.dk/chess/downl/chesmaya.zip | Armando H. Marroquin | freeware |
| chess-condal | `CONDFONT.TTF` from www.enpassant.dk/chess/downl/condal.zip | Armando H. Marroquin | freeware |
| chess-harlequin | `HARLFONT.TTF` from www.enpassant.dk/chess/downl/harlequi.zip | Armando H. Marroquin | freeware |
| chess-kingdom | `KINGFONT.TTF` from www.enpassant.dk/chess/downl/kingdom.zip | Armando H. Marroquin | freeware |
| chess-magnetic | `MAGNFONT.TTF` from www.enpassant.dk/chess/downl/magnetic.zip | Armando H. Marroquin | freeware |
| chess-marroquin | `MARRFONT.TTF` from www.enpassant.dk/chess/downl/marroqui.zip | Armando H. Marroquin | freeware |
| chess-mediaeval | `MVALFONT.TTF` from www.enpassant.dk/chess/downl/medie_tt.zip | Armando H. Marroquin | freeware |
| chess-motif | `MOTIFONT.TTF` from www.enpassant.dk/chess/downl/motif.zip | Armando H. Marroquin | freeware |
| chess-pirat | `PIRATDIA.TTF` from www.enpassant.dk/chess/downl/pirat.zip | Klaus Wolf | freeware |

Fonts whose download no longer works were left out.

### More sets from the same programs

Added once licence terms stopped being a reason to leave artwork out of
training. Terms are given as found. Sets with no stated terms are marked
`"unlicensed": true` in the manifest, and sets that forbid modified copies
`"noderivatives": true`; `--sets open` leaves both out, along with the
noncommercial and freeware sets.

#### More piece sets

Terms below are recorded as found. The project's owner treats licence terms
as no limit on use as training data, since a trained model contains none of
the artwork; provenance is listed so that others can judge. Sets marked
`noncommercial`, `noderivatives`, `freeware` or `unlicensed` in the manifest
are left out by `--sets open` and `boardgen.assets.open_piece_sets()`.

#### Lichess

Source: [lichess-org/lila](https://github.com/lichess-org/lila) at commit
`1f25f6ae91088627103f1e3b6da76fa78e78ff8d`, directory `public/piece`. Terms
as listed in that commit's
[COPYING.md](https://github.com/lichess-org/lila/blob/1f25f6ae91088627103f1e3b6da76fa78e78ff8d/COPYING.md).

| Set | Author | Terms as found | Flag |
| --- | --- | --- | --- |
| monarchy | slither77 | CC-BY-NC-SA-4.0 | noncommercial; twelve WebP files |
| reillycraig | Reilly Craig | no terms stated (licence column blank) | unlicensed |
| riohacha | not stated | no terms stated (author and licence columns blank) | unlicensed |
| shahi-ivory-brown | Tamer Karatekin | "Free for personal and commercial use, but non-derivative non-modify license" (Şahî Chess & Shatranj Font License v1.0) | noderivatives |

#### PyChess

Source: [pychess/pychess](https://github.com/pychess/pychess) at commit
`d434d37d35736601cd8c384c8947ad4e06921f8d`, directory `pieces/`. The
repository as a whole is GPL-3.0; the terms below are those stated for each
set's folder.

| Set | Folder | Author | Terms as found | Flag |
| --- | --- | --- | --- | --- |
| alila | `alila` | Xyvir (per the commit that added it) | no terms stated | unlicensed |
| atopdown | `atopdown` | Xyvir (per the commit that added it) | no terms stated | unlicensed |
| chessmonk | `chessmonk` | not stated | no terms stated | unlicensed |
| freestaunton | `freestaunton` | Eran Karu / Ben Van Vlierden (PyChess ARTISTS) | no terms stated; license.txt only links to forum threads and the author's download | unlicensed |
| merida-new | `merida_new` | Felix Kling | license.txt: "Permission of author" | unlicensed |

#### Lucas Chess

Source: [lukasmonk/lucaschessR2](https://github.com/lukasmonk/lucaschessR2) at
commit `b3ab7678077d6433e45d85f55acac2102e13e82e`, directory
`Resources/Pieces/`. The repository as a whole is GPL-3.0; most piece folders
have no author or licence file, and the terms below are those found for each
folder.

| Set | Folder | Author | Terms as found | Flag |
| --- | --- | --- | --- | --- |
| balestegui | `Balestegui` | not stated | no terms stated | unlicensed |
| berlin-shadow | `Berlin` | Eric Bentzen (Chess Berlin), drawn with a shadow | no terms stated; the Chess Berlin font is "free for personal non-commercial use" | noncommercial |
| book-classic | `Book Classic` | Ben Citak | GPL-2.0 (license.txt) | — |
| book-diagram | `Book Diagram` | Ben Citak | GPL-2.0 (license.txt) | — |
| book-strategie | `Book Strategie` | Ben Citak | GPL-2.0 (license.txt) | — |
| caballo-r | `Caballo-R` | not stated | no terms stated | unlicensed |
| caballo-r-m | `Caballo-R-M` | not stated | no terms stated | unlicensed |
| caballo-r-mm | `Caballo-R-MM` | not stated | no terms stated | unlicensed |
| caballo-r-p | `Caballo-R-P` | not stated | no terms stated | unlicensed |
| caballo-r-rc-c | `Caballo-R-RC-C` | not stated | no terms stated | unlicensed |
| cburnett-dark | `CburnettDark` | Colin M.L. Burnett, recoloured | no separate terms stated; Burnett's set is GPL-2.0-or-later as Lichess lists it | — |
| cburnett-size | `CburnettSize` | Colin M.L. Burnett, resized | no separate terms stated; Burnett's set is GPL-2.0-or-later as Lichess lists it | — |
| etruscan | `Etruscan` | not stated | no terms stated | unlicensed |
| etruscan-clear | `Etruscan-clear` | not stated | no terms stated | unlicensed |
| eyes | `Eyes` | Maurizio Monge | LGPL-2.0 (license.txt, GNU Library General Public License version 2) | — |
| fantasy-alt | `FantasyAlt` | Maurizio Monge | LGPL-2.0 (license.txt) | — |
| internet | `Internet` | not stated | no terms stated | unlicensed |
| jin-alpha | `JinAlpha` | Eric Bentzen (Chess Alpha), as recoloured for the Jin chess client | GPL-2.0 (license.txt); the Chess Alpha artwork is "free for personal non commercial use" | noncommercial |
| kilfiger-shiny | `Kilfiger2` | James Kilfiger, restyled | no separate terms stated; Kilfiger's set is public domain as stated in its files | — |
| montreal | `Montreal` | Gary Katch (Chess Montreal font) | no terms stated; the En Passant font page lists the font as "Freeware (with permission of the author)" | freeware |
| qwertyxp20000 | `QwertyXP20000` | not stated | no terms stated | unlicensed |
| regular-embossed | `Regular2` | Alastair Scott (Chess Regular), restyled | no terms stated; En Passant lists Chess Regular as "Freeware" | freeware |
| shahi-white-gray | `Shahi-White-Gray` | Tamer Karatekin (Şahî), recoloured | no terms stated; the Şahî artwork's licence forbids derivatives | noderivatives |
| staunton-3d | `Staunton 3D` | Marc Graziani | GPL-2.0 (license.txt) | — |

The three Book sets with a white halo draw past their own viewBox. They are
rendered with the viewBox widened by 5% (`"scale": 0.95`), so the halo is
whole. Staunton 3D is taller than wide and is letterboxed.

#### 1Echecs SVG

Source: [MuTsunTsai/1echecs-svg](https://github.com/MuTsunTsai/1echecs-svg) at
commit `1fd2e94846e94995c6ac7fab72ca3f74a1b32f0c`, directory `svg`.

| Set | Author | Terms as found | Flag |
| --- | --- | --- | --- |
| 1echecs | Christian Poisson (1Echecs font); SVG extraction by Mu-Tsun Tsai | no terms stated in the repository; the En Passant font page says "1Echecs is freeware, but if used for more than 10 diagrams, the author would like a copy" | freeware |

#### Fonts from the En Passant collection

Fetched by URL from www.enpassant.dk and checked against recorded hashes.
Terms are from the [font page](https://www.enpassant.dk/chess/fonteng.htm)
and the files in each zip.

| Set | File and source | Author | Terms as found | Flag |
| --- | --- | --- | --- | --- |
| chess-regular | `CHEQ_TT.TTF` from www.enpassant.dk/chess/downl/cheq_tt.zip | Alastair Scott, after Adobe's Cheq | page: "Freeware"; no licence text; the font's name table says "Copyright 1991, Atech Software, Carlsbad CA" | freeware |
| traveller-standard | `STD.TTF` from www.enpassant.dk/chess/downl/tds.zip | Alan Cowderoy | page: "Freeware"; the font's notes state no terms | freeware |
| chess-alfonso | `ALFOCHES.TTF` from www.enpassant.dk/chess/downl/alfonso.zip | Armando H. Marroquin | README: "The font is freeware"; no licence text | freeware |
| chess-line | `LINEFONT.TTF` from www.enpassant.dk/chess/downl/chesline.zip | Armando H. Marroquin | README: "The font is freeware"; no licence text | freeware |

#### Still left out

- Not the six chess pieces, or piece type hidden: Lucas Chess Abxtadt (abstract
  shapes), Cartoon (animals), Freak (people), Prmi (cats), Skulls, Kidsdraw
  (children's drawings, pawn as a triangle); Chess Millennia (queen and rook
  drawn alike); Lichess mono and disguised.
- White and black not told apart: Lucas Chess Balestegui2 (black drawn as an
  outline only).
- Copies of artwork already listed: PyChess regular (Chess Regular), magnetic,
  maya, pirat, alfonso; Lucas Chess AlfonsoX, Condal, Magnetic, Maya, Pirat,
  Regular, Chessicons; skak-svg (the skak design already present as SkakNew);
  Chess Alpha2 (Chess Alpha, re-spaced for text). Compared by looking.
- Not downloaded, taken by name to be sets already listed: Lucas Chess Alpha,
  Cardinalv1, Cburnett, Celtic, Fantasy, Kilfiger, Leipzig, Merida, Spatial,
  Shahi-Ivory-Brown; Lichess kosal.
- Download no longer available from its author: Chess Plain (Alan Hickey) and
  ChessOle; not found on CTAN or another authoritative mirror.

### Sets deliberately not used

Left out because the pieces cannot be labelled reliably: sets that draw both
sides alike or nearly so (mono, chessicons, metaltops, Balestegui2), sets
that hide or replace the piece types (disguised, Abxtadt, Cartoon, Kidsdraw,
Freak, Prmi, Skulls, Millennia), and copies of artwork already listed.

## Board textures and positions

`tools/fetch_boards.py` and `tools/fetch_positions.py` download these; the
manifests are [`assets/boards.json`](assets/boards.json) and
[`assets/positions.json`](assets/positions.json).

| Data | Source | Author | Terms |
| --- | --- | --- | --- |
| 24 board images | lichess-org/lila, `public/images/board` | the lila authors and pirouetti | AGPL-3.0-or-later |
| 13 pairs of square textures | pychess/pychess, `boards/` | not stated | none stated for the boards; the repository is GPL-3.0 |
| 15 board textures | Isarhamster/chessx, `data/themes/boards` | not stated | none stated for the boards; the repository is GPL-2.0-or-later |
| About 60,000 puzzle positions | database.lichess.org | Lichess | CC0 |

## Scanned books, screenshots and imported boards

BoardNet v5 and later are also trained on real board images. None of the images
are stored in this repository; the tools below fetch most of them again.

| Data | Boards | Source | Terms |
| --- | ---: | --- | --- |
| Wikisource diagrams | 306 | English Wikisource page scans of seven books, 1849 to 1921, with the positions volunteers typed in. `tools/fetch_wikisource.py`; rights of each scan are saved in `files.json` | Public-domain scans; transcriptions CC BY-SA 4.0 |
| Internet Archive diagrams | 802 | Page scans of the seventeen items below. `tools/fetch_ia_diagrams.py`; outlines and positions are in [`assets/archive_diagrams.json`](assets/archive_diagrams.json) | As each item states, below |
| More book diagrams | 1,021 | Page scans of the 36 items in the second list below, from BoardNet v6 on. Outlines and positions are in [`assets/book_diagrams.json`](assets/book_diagrams.json); the pages are not fetched by a script | As each item states, below |
| Book diagrams, second collection | 3,538 | Pages of the 105 items in the third list below, from BoardNet v7 on. Outlines and positions are in [`assets/book_diagrams_2.json`](assets/book_diagrams_2.json); the pages are not fetched by a script. 2,790 are trained on; 748, on pages held back, are a test | As each item states, below |
| Book diagrams, never trained on | 454 | Pages of the 22 items in the last list below: a test of books the reader has not seen. In the same file, as set `c` | As each item states, below |
| Typed diagrams | 166 | Project Gutenberg ebook 5614, Edward Lasker's *Chess Strategy*: scans of the printed diagrams, with the positions a volunteer typed into the plain-text edition. `tools/fetch_gutenberg_diagrams.py`. A test only | Public domain in the USA; Project Gutenberg License |
| Chess Positions | 100,000 | "Chess Positions" by koryakinp on Kaggle, from the Hugging Face mirror `smallchess/kaggle-chess-positions`. `tools/fetch_chess_positions.py`. 79,939 used for training, 20,061 kept as a test | Labelled CC0 by its author; the boards are drawn with piece artwork whose terms are not stated |
| Lichess screenshots | 48 | Captures of the Lichess analysis board | Lichess artwork, under the piece sets' licences above |
| chess.com app screenshots | 28 | Taken by hand in the phone app; private, not distributed | chess.com's artwork; no licence |
| Private photos | 548 | Photographs of diagrams in copyrighted books and e-books; private, not distributed | No licence |

Internet Archive items. All were published before 1930. The positions in
`assets/archive_diagrams.json` are our own labels and are under this
repository's licence.

| Item | Title | Boards | Rights as the Archive states them |
| --- | --- | ---: | --- |
| [`americanchessnu00gilbgoog`](https://archive.org/details/americanchessnu00gilbgoog) | American chess-nuts: a collection of problems (1868) | 106 | marked not in copyright |
| [`chessfundamental00capa`](https://archive.org/details/chessfundamental00capa) | Chess fundamentals (1921) | 42 | marked not in copyright |
| [`TavernerChessProblemsMadeEasy`](https://archive.org/details/TavernerChessProblemsMadeEasy) | Chess problems made easy (1924) | 134 | Public Domain Mark |
| [`chessstrategy00lask`](https://archive.org/details/chessstrategy00lask) | Chess strategy (1921) | 42 | no rights statement |
| [`derschachwettka00tarrgoog`](https://archive.org/details/derschachwettka00tarrgoog) | Der schachwettkampf Lasker-Tarrasch um die weltmeisterschaft im aug… | 46 | marked not in copyright |
| [`lesphinxjournal00jourgoog`](https://archive.org/details/lesphinxjournal00jourgoog) | Le Sphinx: journal des échecs (1866) | 23 | marked not in copyright |
| [`nordiskskaktide00unkngoog`](https://archive.org/details/nordiskskaktide00unkngoog) | Nordisk skaktidende (1874) | 3 | marked not in copyright |
| [`RevistaDeAjedrezVol.11889`](https://archive.org/details/RevistaDeAjedrezVol.11889) | Revista De Ajedrez Vol. 1 1889 (1889) | 8 | Public Domain Mark |
| [`the-british-chess-magazine-volume-12-1892`](https://archive.org/details/the-british-chess-magazine-volume-12-1892) | The British Chess Magazine Volume 12 1892 (1892) | 77 | no rights statement |
| [`the-british-chess-magazine-volume-27-1907`](https://archive.org/details/the-british-chess-magazine-volume-27-1907) | The British Chess Magazine Volume 27 1907 (1907) | 40 | no rights statement |
| [`the-british-chess-magazine-volume-46-1926`](https://archive.org/details/the-british-chess-magazine-volume-46-1926) | The British Chess Magazine Volume 46 1926 (1926) | 43 | no rights statement |
| [`championshipmat00hoffgoog`](https://archive.org/details/championshipmat00hoffgoog) | The Championship match : Lasker v. Tarrasch (1908) | 13 | marked not in copyright |
| [`chessplayerstext00stau_0`](https://archive.org/details/chessplayerstext00stau_0) | The chess-player's text book (1849) | 22 | no known copyright restrictions stated |
| [`cu31924029919820`](https://archive.org/details/cu31924029919820) | The Hastings chess tournament 1895. Containing the authorised accou… | 40 | no rights statement |
| [`middlegameinches00znos`](https://archive.org/details/middlegameinches00znos) | The middle game in chess (1922) | 34 | marked not in copyright |
| [`modernchessinstr00steirich`](https://archive.org/details/modernchessinstr00steirich) | The modern chess instructor (1889) | 91 | marked not in copyright |
| [`bub_gb_wRNBAAAAYAAJ`](https://archive.org/details/bub_gb_wRNBAAAAYAAJ) | Wiener Schach-Zeitung (1855) | 38 | Public Domain Mark |

More books, from BoardNet v6 on. 1,021 boards from the 36 items below, most
of them printed after 1930 and many still in copyright. The page images are
not stored here and no script fetches them: each page was rendered from the
item's PDF, 1,400 pixels wide. Outlines and positions are in
[`assets/book_diagrams.json`](assets/book_diagrams.json), which also marks
the 228 boards on pages held back from training as a test;
`tools/book_labels.py restore` turns it into label files. The positions are
our own labels and are under this repository's licence.

| Item | Title | Boards | Rights as the source states them |
| --- | --- | ---: | --- |
| [`stammaongameofch00stam`](https://archive.org/details/stammaongameofch00stam) | Stamma on the game of chess; containing numerous openings of games… (1818) | 28 | no rights statement |
| [`chessplayerillus00walkiala`](https://archive.org/details/chessplayerillus00walkiala) | The chess player : illustrated with engravings and diagrams (1841) | 19 | no rights statement |
| [`bub_gb_ohIXAAAAYAAJ_2`](https://archive.org/details/bub_gb_ohIXAAAAYAAJ_2) | Schach-almanach (1846) | 31 | Public Domain Mark |
| [`berlinerschache00lasagoog`](https://archive.org/details/berlinerschache00lasagoog) | Berliner Schach-erinnerungen nebst den Spielen des Greco und Lucen… (1859) | 37 | no rights statement |
| [`theoretischprak00dufrgoog`](https://archive.org/details/theoretischprak00dufrgoog) | Theoretisch-praktisches handbuch des schachspiels (1863) | 40 | no rights statement |
| [`deutscheschachz02unkngoog`](https://archive.org/details/deutscheschachz02unkngoog) | Deutsche Schachzeitung : amtl. Organ d. Deutschen Schachbundes (1872) | 37 | no rights statement |
| [`grossesschachha00zukegoog`](https://archive.org/details/grossesschachha00zukegoog) | Grosses schach-handbuch; ein vollständiger und leicht fasslicher… (1873) | 39 | no rights statement |
| [`analisisdeljueg00vzgoog`](https://archive.org/details/analisisdeljueg00vzgoog) | Analisis del juego de ajedrez: Libro a proposito para que pueda ap… (1874) | 3 | no rights statement |
| [`20200309_20200309_0752`](https://archive.org/details/20200309_20200309_0752) | Шахматы и основы их стратегии (1924) | 42 | Public Domain Mark |
| [`aprimerofchess`](https://archive.org/details/aprimerofchess) | A Primer Of Chess (1935) | 25 | no rights statement |
| [`B-001-028-021-ALL`](https://archive.org/details/B-001-028-021-ALL) | Середина игры в шахматной партии (1961) | 41 | no rights statement |
| [`chessforyoungbeginners`](https://archive.org/details/chessforyoungbeginners) | Chess For Young Beginners (1975) | 27 | no rights statement |
| [`my-system-2020`](https://archive.org/details/my-system-2020) | My System (1977) | 26 | no rights statement |
| [`chess-miniatures`](https://archive.org/details/chess-miniatures) | шахматные миниатюры (1978) | 39 | no rights statement |
| [`B-001-028-014-ALL`](https://archive.org/details/B-001-028-014-ALL) | Typische Fehler (1980) | 40 | no rights statement |
| [`20220319_20220319_1333`](https://archive.org/details/20220319_20220319_1333) | Theory of Chess Openings (Russian) (1984) | 14 | no rights statement |
| [`B-001-028-060-ALL`](https://archive.org/details/B-001-028-060-ALL) | Теория ладейных окончаний (1986) | 41 | no rights statement |
| [`your-first-move-sokolsky-raduga`](https://archive.org/details/your-first-move-sokolsky-raduga) | Your First Move - Chess for Beginners (1987) | 26 | no rights statement |
| [`B-001-028-046-ALL`](https://archive.org/details/B-001-028-046-ALL) | Шахматные задачи-миниатюры (1987) | 42 | no rights statement |
| [`1997ChessTeachingManual`](https://archive.org/details/1997ChessTeachingManual) | Chess Teaching Manual (1997) | 26 | copying allowed within schools for teaching only |
| [`logicalchess_movebymove`](https://archive.org/details/logicalchess_movebymove) | Logical Chess: Move By Move - Every Move Explained (1998) | 26 | no rights statement |
| [`thecompletebookofchessstrategy`](https://archive.org/details/thecompletebookofchessstrategy) | The Complete Book of Chess Strategy: Grandmaster Techniques from A… (1998) | 25 | no rights statement |
| [`rochade-europa-199910`](https://archive.org/details/rochade-europa-199910) | Rochade Europa Oktober 1999 (1999) | 41 | no rights statement |
| [`2010AjedrezYSuEnsenanza`](https://archive.org/details/2010AjedrezYSuEnsenanza) | Ajedrez y su enseñanza: libro de aperturas (2010) | 40 | CC BY-SA 3.0 |
| [`chessvisualizationcourse_book1`](https://archive.org/details/chessvisualizationcourse_book1) | Chess Visualization Course - Book 1: General Tactics (2011) | 43 | no rights statement |
| [`2013AjedrezParaLaEnseanzaPrimaria`](https://archive.org/details/2013AjedrezParaLaEnseanzaPrimaria) | Ajedrez para la enseñanza primaria (2013) | 25 | CC BY-NC-SA 3.0 |
| [`062scachdamorinenglish`](https://archive.org/details/062scachdamorinenglish) | 062 Scach D'amor In English (2015) | 5 | © Govert Westerveld |
| [`dvoretskys-endgame-manual`](https://archive.org/details/dvoretskys-endgame-manual) | Dvoretsky's Endgame Manual (2015) | 26 | no rights statement |
| [`1000-chess-exercises-mate-in-2-moves`](https://archive.org/details/1000-chess-exercises-mate-in-2-moves) | 1000 Chess Exercises Mate In 2 Moves (2018) | 40 | no rights statement |
| [`1001CombinacionesDeMate`](https://archive.org/details/1001CombinacionesDeMate) | 1001 Combinaciones De Mate | 40 | no rights statement |
| [`AjedrezEnPrimaria`](https://archive.org/details/AjedrezEnPrimaria) | Ajedrez En Primaria | 36 | no rights statement |
| [`ajedrez-para-dummies-20112016-james-eade`](https://archive.org/details/ajedrez-para-dummies-20112016-james-eade) | Ajedrez Para Dummies 20112016 James Eade | 40 | no rights statement |
| Forward Chess reader, free sample | Chess Fundamentals - Forward Chess sample | 1 | publisher preview; no licence |
| [Google Books preview](https://books.google.com/books?id=xMz0EAAAQBAJ) | Chess for Beginners - DK | 4 | publisher preview; no licence |
| [`manualsonline-id-0b42e125-5be7-46d6-a0af-513da39adc70`](https://archive.org/details/manualsonline-id-0b42e125-5be7-46d6-a0af-513da39adc70) | Excalibur electronic Video Games 9.01E-02 User Guide | 4 | no rights statement |
| [Google Books preview](https://books.google.com/books?id=9gQKKtGeRLkC) | Key Chess Puzzles: Sacrificial Chess | 2 | publisher preview; no licence |

Second collection, from BoardNet v7 on. 3,538 boards from the 105 items
below, gathered on 29 November 2026 for piece styles the reader had not met:
books and magazines from 1813 to the 2020s, most of them in copyright, and some
free PDFs from publishers' and teachers' sites. As before, the page images
are not stored here and no script fetches them. Outlines and positions are in
[`assets/book_diagrams_2.json`](assets/book_diagrams_2.json), which marks the
748 boards on pages held back from training; `tools/book_labels_2.py restore`
turns it into label files. The positions are our own labels and are under
this repository's licence.

| Item | Title | Boards | Held back | Rights as the source states them |
| --- | --- | ---: | ---: | --- |
| [`01.-manual-de-ajedrez-autor-fernando-braga-pedro-criado-claudia-minzer-y-jose-montoto`](https://archive.org/details/01.-manual-de-ajedrez-autor-fernando-braga-pedro-criado-claudia-minzer-y-jose-montoto) | 01. Manual De Ajedrez Autor Fernando Braga, Pedro Criado, Claudia… | 72 | 15 | no rights statement |
| [`02.-fundamentos-del-ajedrez-autor-uvencio-blanco`](https://archive.org/details/02.-fundamentos-del-ajedrez-autor-uvencio-blanco) | 02. Fundamentos Del Ajedrez Autor Uvencio Blanco | 45 | 9 | no rights statement |
| [`04.-abc-do-xadrez-guia-de-aprendizagem-autor-fernanda-marinho`](https://archive.org/details/04.-abc-do-xadrez-guia-de-aprendizagem-autor-fernanda-marinho) | 04. ABC Do Xadrez Guia De Aprendizagem Autor Fernanda Marinho | 20 | 4 | no rights statement |
| [`09.-manual-basico-de-xadrez-autor-mario-lucio-zico`](https://archive.org/details/09.-manual-basico-de-xadrez-autor-mario-lucio-zico) | 09. Manual Básico De Xadrez Autor Mário Lúcio Zico | 8 | 2 | no rights statement |
| [thinkerspublishing.com](https://thinkerspublishing.com/wp-content/uploads/2021/03/1.e4.pdf) | 1.e4! The Chess Bible (publisher sample) | 12 | 3 | free PDF on the site; no rights statement |
| [`problemidiscacc00orsigoog`](https://archive.org/details/problemidiscacc00orsigoog) | 100 problemi di scacchi (1895) | 30 | 6 | no rights statement |
| [`problemidiscacc00vallgoog`](https://archive.org/details/problemidiscacc00vallgoog) | 100 problemi di scacchi ... (1878) | 30 | 6 | no rights statement |
| [creachess.com](http://www.creachess.com/livres/imgs/livres-gratuits/1000-exercices-echecs-mat-en-2-vol-2.pdf) | 1000-exercices-echecs-mat-en-2-vol-2 | 44 | 10 | © 2018 Regis Warisse |
| [`101dicasdeimportantesxadrez`](https://archive.org/details/101dicasdeimportantesxadrez) | 101 Dicas De Importantes Xadrez | 5 | 1 | no rights statement |
| [`101_Questions_on_How_to_Play_Chess_Fred_Wilson`](https://archive.org/details/101_Questions_on_How_to_Play_Chess_Fred_Wilson) | 101 questions on how to play chess (1994) | 46 | 9 | no rights statement |
| [`24leccionesdeajedrezgarrikasparov`](https://archive.org/details/24leccionesdeajedrezgarrikasparov) | 24 Lecciones De Ajedrez Garri Kasparov | 43 | 9 | no rights statement |
| [newinchess.com](https://www.newinchess.com/50-mistakes-you-should-know) | 50 Mistakes You Should Know (public sample) | 17 | 4 | free PDF on the site; no rights statement |
| [`64-1975`](https://archive.org/details/64-1975) | 64 Russian Chess magazine 1975 | 27 | 6 | no rights statement |
| [`acourseinchesstactics`](https://archive.org/details/acourseinchesstactics) | A Course In Chess Tactics (2019) | 44 | 9 | CC BY-NC-ND 4.0 |
| [`agostini-xadrez-basico`](https://archive.org/details/agostini-xadrez-basico) | Agostini Xadrez Básico | 28 | 6 | no rights statement |
| [`1990Ajedrez`](https://archive.org/details/1990Ajedrez) | Ajedrez (1990) | 40 | 8 | CC BY-NC-SA 3.0 |
| [`ajedrez-elementos-de-tactica_202403`](https://archive.org/details/ajedrez-elementos-de-tactica_202403) | AJEDREZ ELEMENTOS DE TACTICA | 22 | 5 | no rights statement |
| [`amusementsinche00tomlgoog`](https://archive.org/details/amusementsinche00tomlgoog) | Amusements in chess (1845) | 39 | 8 | marked not in copyright |
| [`anlisisdeljuego00algagoog`](https://archive.org/details/anlisisdeljuego00algagoog) | Análisis del juego de ajedrez (1887) | 22 | 4 | marked not in copyright |
| [`apostila-de-xadrez-ni-veis-iniciantes-e-ba-sico`](https://archive.org/details/apostila-de-xadrez-ni-veis-iniciantes-e-ba-sico) | Apostila De Xadrez NÍ VEIS INICIANTES E BÁ SICO | 41 | 8 | no rights statement |
| [`apostila-xadrez-basico`](https://archive.org/details/apostila-xadrez-basico) | Apostila Xadrez Básico | 27 | 5 | no rights statement |
| [`betterchessforyoungplayers`](https://archive.org/details/betterchessforyoungplayers) | Better Chess For Young Players (1979) | 44 | 9 | no rights statement |
| [`brooklynchessch00mugoog`](https://archive.org/details/brooklynchessch00mugoog) | Brooklyn Chess Chronicle (1883) | 35 | 7 | marked not in copyright |
| [`chesscollege3_technique`](https://archive.org/details/chesscollege3_technique) | Chess College 3: Technique - A step-by-step guide to chess excelle… | 44 | 10 | no rights statement |
| [`cu31924029919663`](https://archive.org/details/cu31924029919663) | Chess gems: Some of the finest examples of chess strategy, by anci… | 45 | 9 | no rights statement |
| [`chessinphiladel00unkngoog`](https://archive.org/details/chessinphiladel00unkngoog) | Chess in Philadelphia : a brief history of the game in Philadelphi… | 18 | 4 | marked not in copyright |
| [newinchess.com](https://www.newinchess.com/chess-informant-167) | Chess Informant 167 (public sample) | 23 | 5 | free PDF on the site; no rights statement |
| [`chessismylife`](https://archive.org/details/chessismylife) | Chess Is My Life: Autobiography and Games (1978) | 44 | 10 | no rights statement |
| [`chessmiddlegames_essentialknowledge`](https://archive.org/details/chessmiddlegames_essentialknowledge) | Chess Middlegames: Essential Knowledge (1996) | 44 | 9 | no rights statement |
| [`chessproblems00piergoog`](https://archive.org/details/chessproblems00piergoog) | Chess problems (1873) | 44 | 9 | marked not in copyright |
| [`chessproblems00carp`](https://archive.org/details/chessproblems00carp) | Chess problems (1886) | 44 | 9 | no known copyright restrictions stated |
| [`chesspsychology_thewilltowin`](https://archive.org/details/chesspsychology_thewilltowin) | Chess Psychology: The Will to Win! (2013) | 44 | 10 | no rights statement |
| [`ChessReview1935`](https://archive.org/details/ChessReview1935) | Chess Review 1935 (2017) | 37 | 9 | no rights statement |
| [`chesstactics_volume2`](https://archive.org/details/chesstactics_volume2) | Chess Tactics - Volume 2 (2009) | 44 | 10 | no rights statement |
| [russell-enterprises.com](https://www.russell-enterprises.com/russell-enterprises/chess-tests) | Chess Tests — Russell Enterprises, LLC (public sample) | 11 | 3 | © 2019 Leonid and Inna Dvoretsky; all rights reserved |
| [`chessworldtitlecontendersandtheirstyles`](https://archive.org/details/chessworldtitlecontendersandtheirstyles) | Chess World Title Contenders and Their Styles (2002) | 44 | 9 | no rights statement |
| [`Chess_How_to_Improve_Your_Technique`](https://archive.org/details/Chess_How_to_Improve_Your_Technique) | Chess: how to improve your technique (1974) | 34 | 7 | no rights statement |
| [`chesstheorypract00stau`](https://archive.org/details/chesstheorypract00stau) | Chess: theory & practice; containing the laws & history of the gam… | 22 | 5 | marked not in copyright |
| [`coffeehousechesstactics`](https://archive.org/details/coffeehousechesstactics) | Coffeehouse Chess Tactics: An astonishing trip into the world of c… | 44 | 9 | no rights statement |
| [russell-enterprises.com](https://www.russell-enterprises.com/russell-enterprises/common-sense-in-chess) | Common Sense in Chess — Russell Enterprises, LLC (public sample) | 10 | 3 | © 2007 Bruce Alberston; all rights reserved |
| [`concisechess_thecompactguideforbeginners`](https://archive.org/details/concisechess_thecompactguideforbeginners) | Concise Chess: The Compact Guide for Beginners (2003) | 45 | 9 | no rights statement |
| [`bronstein-david-corona-mundial-de-ajedrez-kasparov-karpov-sevilla-87-raduga-1988`](https://archive.org/details/bronstein-david-corona-mundial-de-ajedrez-kasparov-karpov-sevilla-87-raduga-1988) | Corona Mundial De Ajedrez Kasparov Karpov Sevilla, 87 (1988) | 44 | 9 | no rights statement |
| [ma62.fr](https://www.ma62.fr/LIVRES_JEUX/JEUX%20ECHEQUES/CERB_Initiation_au_jeu_echecs.pdf) | CREB: Initiation au jeu d echecs, tome 7, 4e edition | 48 | 11 | free PDF on the site; no rights statement |
| [`deutscheswochen00ranngoog`](https://archive.org/details/deutscheswochen00ranngoog) | Deutsches Wochenschach und Berliner Schachzeitung. (1890) | 44 | 10 | marked not in copyright |
| [russell-enterprises.com](https://www.russell-enterprises.com/russell-enterprises/draw-the-art-of-the-half-point-in-chess) | Draw!The Art of the Half-Point in Chess — Russell Enterprises, LLC… | 14 | 4 | free PDF on the site; no rights statement |
| [educachess.org](https://www.educachess.org/media/es/et_1_g_es.pdf) | Educachess: Juega y aprende 1, guia | 21 | 5 | © Balàgium Editors and the authors; all rights reserved |
| [`euwe-max-prins-l-ajedrez-inmortal-de-capablanca-1959-ocr-356p`](https://archive.org/details/euwe-max-prins-l-ajedrez-inmortal-de-capablanca-1959-ocr-356p) | Euwe Max & Prins L Ajedrez Inmortal De Capablanca, 1959 OCR, 356p | 44 | 9 | no rights statement |
| [newinchess.com](https://www.newinchess.com/everyone-s-first-chess-workbook) | Everyone's First Chess Workbook - New In Chess (public sample) | 30 | 7 | free PDF on the site; no rights statement |
| [`aagaard-excelling-at-positional-chess`](https://archive.org/details/aagaard-excelling-at-positional-chess) | Excelling At Positional Chess (2003) | 10 | 2 | no rights statement |
| [infinitechess.fide.com](https://infinitechess.fide.com/wp-content/uploads/2022/09/Program_19.11.2021.pdf) | FIDE Infinite Chess: Methodological guide | 45 | 10 | free PDF on the site; no rights statement |
| [`handbuchdesscha00schagoog`](https://archive.org/details/handbuchdesscha00schagoog) | Handbuch des Schachspiels (1874) | 16 | 3 | marked not in copyright |
| [`hetschaakspelut00bgoog`](https://archive.org/details/hetschaakspelut00bgoog) | Het Schaakspel: uịtmakende twee en vijftig schaakproblema's (1875) | 1 | 0 | no rights statement |
| [`how-to-play-combinative-chess_202410`](https://archive.org/details/how-to-play-combinative-chess_202410) | How To Play Combinative Chess (1981) | 44 | 9 | no rights statement |
| [olimpbase.org](https://www.olimpbase.org/leagueES/Jaque/Jaque%20N%C2%B0%20427.pdf) | Jaque, issue 427 | 43 | 9 | free PDF on the site; no rights statement |
| [thinkerspublishing.com](https://thinkerspublishing.com/wp-content/uploads/2021/08/Concepts-of-Chess-1-The-Hedgehog.pdf) | Key Concepts in Chess 1: The Hedgehog (publisher sample) | 11 | 2 | © 2021 Herman Grooten; all rights reserved |
| [`lartedicostruir01vallgoog`](https://archive.org/details/lartedicostruir01vallgoog) | L'arte di costruire i problemi di scacchi (1891) | 33 | 8 | no rights statement |
| [`LaEnsenanzaDelAjedrez.DidacticaDelGradoCompleto`](https://archive.org/details/LaEnsenanzaDelAjedrez.DidacticaDelGradoCompleto) | La enseñanza del ajedrez: Didáctica del grado completo | 31 | 6 | may be reproduced with credit |
| [`LaPartidaDeAjedrezATravsDeSuDesarrolloAlexeiP.Sokolsky1976Ocr`](https://archive.org/details/LaPartidaDeAjedrezATravsDeSuDesarrolloAlexeiP.Sokolsky1976Ocr) | La Partida De Ajedrez A Través De Su Desarrollo Alexei P. Sokolsky… | 44 | 9 | no rights statement |
| [`bub_gb_UBRBAAAAYAAJ`](https://archive.org/details/bub_gb_UBRBAAAAYAAJ) | La Régence; journal des échecs (1849) | 30 | 6 | Public Domain Mark |
| [cm.littlechesschamps.com](https://cm.littlechesschamps.com/downloads/LearningChess_Lessons_for_Beginners_-_Workbook_for_Students_Vol_1.pdf) | LearningChess Lessons for Beginners: Student Workbook Vol 1 | 95 | 20 | © LearningChess; non-commercial use only |
| [`leerboekvanhets00lindgoog`](https://archive.org/details/leerboekvanhets00lindgoog) | Leerboek van het schaakspel ... (1876) | 26 | 5 | no rights statement |
| [`lessonswithagrandmasterIII`](https://archive.org/details/lessonswithagrandmasterIII) | Lessons With A Grandmaster III: Strategic and tactical ideas in mo… | 44 | 9 | no rights statement |
| [russell-enterprises.com](https://www.russell-enterprises.com/russell-enterprises/lets-play-chess) | Let’s Play ChessA Step-by-Step Guide for New Players — Russell Ent… | 13 | 3 | © 2009 Bruce Pandolfini; all rights reserved |
| [creachess.com](http://www.creachess.com/livres/imgs/livres-gratuits/livre-1000-exercices-et-puzzles-echecs.pdf) | livre-1000-exercices-et-puzzles-echecs | 44 | 8 | free PDF on the site; no rights statement |
| [`manuais-de-xadrez-sesc-gratuitos`](https://archive.org/details/manuais-de-xadrez-sesc-gratuitos) | Manuais de Xadrez - SESC - Gratuitos | 33 | 7 | no rights statement |
| [josesande.com](https://josesande.com/chess/manual-iniciacion-ajedrez-adultos/manual-iniciacion-ajedrez-adultos.pdf) | manual-iniciacion-ajedrez-adultos | 62 | 12 | © Jose Sande, 2026; free to download and use |
| [newinchess.com](https://www.newinchess.com/mastering-chess-defence) | Mastering Chess Defence (public sample) | 26 | 6 | free PDF on the site; no rights statement |
| [newinchess.com](https://www.newinchess.com/mastering-positional-chess-naroditsky) | Mastering Positional Chess (public sample) | 24 | 5 | free PDF on the site; no rights statement |
| [`MaxEuweTheDevelopmentOfChessStyle`](https://archive.org/details/MaxEuweTheDevelopmentOfChessStyle) | Max Euwe The Development Of Chess Style (2018) | 44 | 9 | no rights statement |
| [`morphysgamesofch00morpiala`](https://archive.org/details/morphysgamesofch00morpiala) | Morphy's games of chess, being the best games played by the distin… | 44 | 9 | marked not in copyright |
| [`nigel-shorts-chess-skills`](https://archive.org/details/nigel-shorts-chess-skills) | Nigel Short’s Chess Skills (1989) | 10 | 3 | no rights statement |
| [`o-jogo-de-xadrez`](https://archive.org/details/o-jogo-de-xadrez) | O Jogo De Xadrez (2021) | 14 | 3 | no rights statement |
| [`onehundredchessp00peariala`](https://archive.org/details/onehundredchessp00peariala) | One hundred chess problems (1883) | 44 | 9 | marked not in copyright |
| [`pachman-ludeck-tactica-moderna-en-ajedrez-tomo-i`](https://archive.org/details/pachman-ludeck-tactica-moderna-en-ajedrez-tomo-i) | Pachman Ludeck Tactica Moderna En Ajedrez Tomo I | 44 | 9 | no rights statement |
| [`pachman-ludek-estrategia-moderna-en-ajedrez`](https://archive.org/details/pachman-ludek-estrategia-moderna-en-ajedrez) | Pachman Ludek Estrategia Moderna En Ajedrez | 44 | 9 | no rights statement |
| [`andrei_volokitin__grabinsky_-_perfect_your_chess`](https://archive.org/details/andrei_volokitin__grabinsky_-_perfect_your_chess) | Perfect Your Chess (2007) | 44 | 10 | no rights statement |
| [`practicalchesse00kenngoog`](https://archive.org/details/practicalchesse00kenngoog) | Practical chess exercises, intended as a sequel to the practical c… | 8 | 2 | no rights statement |
| [newinchess.com](https://www.newinchess.com/rock-solid-chess) | Rock Solid Chess - Volume 1 (public sample) | 35 | 8 | free PDF on the site; no rights statement |
| [fefb.be](https://www.fefb.be/images/Documents/Syllabus.pdf) | Syllabus | 41 | 8 | free PDF on the site; no rights statement |
| [`teoriaepraticad01salvgoog`](https://archive.org/details/teoriaepraticad01salvgoog) | Teoria e pratica del giuoco degli scacchi; (1885) | 26 | 5 | no rights statement |
| [`Test_Improve_Your_Chess`](https://archive.org/details/Test_Improve_Your_Chess) | Test and improve your chess : numerical evaluation and other impro… | 44 | 9 | no rights statement |
| [`bookofchessconta01agne`](https://archive.org/details/bookofchessconta01agne) | The book of chess: containing the rudiments of the game, and eleme… | 44 | 9 | no known copyright restrictions stated |
| [`bookoffirstameri00fisk`](https://archive.org/details/bookoffirstameri00fisk) | The book of the first American chess congress; (1859) | 34 | 7 | no known copyright restrictions stated |
| [`chessopenings00bird`](https://archive.org/details/chessopenings00bird) | The chess openings (1880) | 23 | 5 | no known copyright restrictions stated |
| [newinchess.com](https://www.newinchess.com/the-hidden-laws-of-chess) | The Hidden Laws of Chess (public sample) | 33 | 8 | free PDF on the site; no rights statement |
| [newinchess.com](https://www.newinchess.com/media/wysiwyg/product_pdf/9125.pdf) | The Silicon Road to Chess Improvement (publisher sample) | 44 | 10 | free PDF on the site; no rights statement |
| [`bronstein-david-the-wold-chess-crown-challenge-kasparov-v.-kaprov-seville-87`](https://archive.org/details/bronstein-david-the-wold-chess-crown-challenge-kasparov-v.-kaprov-seville-87) | The Wold Chess Crown Challenge Kasparov V. Kaprov Seville 87 (1988) | 44 | 9 | no rights statement |
| [`worksofdamianoru00sarriala`](https://archive.org/details/worksofdamianoru00sarriala) | The works of Damiano, Ruy-Lopez, and Salvio on the game of chess (… | 1 | 0 | no rights statement |
| [`torneointernacioluis`](https://archive.org/details/torneointernacioluis) | Torneo internacional de ajedrez, Mar del Plata, 1941 (1941) | 44 | 9 | no rights statement |
| [`traitdujeudesch00lewigoog`](https://archive.org/details/traitdujeudesch00lewigoog) | Traité du jeu des échecs (1846) | 6 | 3 | no rights statement |
| [`wienerschachzei01vergoog`](https://archive.org/details/wienerschachzei01vergoog) | Wiener Schachzeitung (1908) | 43 | 9 | marked not in copyright |
| [`winning-chess-tactics`](https://archive.org/details/winning-chess-tactics) | Winning Chess Tactics (1992) | 44 | 10 | no rights statement |
| [`xadrez-para-iniciantes-prof-luciano-gomes-de-sousa`](https://archive.org/details/xadrez-para-iniciantes-prof-luciano-gomes-de-sousa) | Xadrez Para Iniciantes Prof Luciano Gomes De Sousa | 36 | 8 | no rights statement |
| [`XadrezVitoriosoEstrategiasYasserSeirawan`](https://archive.org/details/XadrezVitoriosoEstrategiasYasserSeirawan) | Xadrez Vitorioso Estrategias Yasser Seirawan | 44 | 10 | no rights statement |
| [`yusupov-artur-build-up-your-chess-1-the-fundamentals`](https://archive.org/details/yusupov-artur-build-up-your-chess-1-the-fundamentals) | Yusupov, Artur Build Up Your Chess 1 The Fundamentals (2024) | 44 | 9 | no rights statement |
| [`zurich-international-chess-tournament-1953`](https://archive.org/details/zurich-international-chess-tournament-1953) | zurich-international-chess-tournament-1953 (2020) | 44 | 9 | no rights statement |
| [`B-001-031-168-ALL`](https://archive.org/details/B-001-031-168-ALL) | Šahovski informator [0015] XV / Шахматный информатор / Chess infor… | 44 | 9 | no rights statement |
| [`20200723_vasilievskij_igra`](https://archive.org/details/20200723_vasilievskij_igra) | Игра въ шахматы (1912) | 2 | 0 | Public Domain Mark |
| [`20200724_good_chess`](https://archive.org/details/20200724_good_chess) | Как научиться хорошо играть въ шахматы (1906) | 9 | 1 | Public Domain Mark |
| [`B-001-036-761-ALL`](https://archive.org/details/B-001-036-761-ALL) | Малыши играют в шахматы. Книга для воспитателя детского сада. Из о… | 21 | 4 | no rights statement |
| [`B-001-052-137-ALL`](https://archive.org/details/B-001-052-137-ALL) | Учитесь играть в шахматы (1966) | 43 | 9 | no rights statement |
| [`20200724_nejman_chess`](https://archive.org/details/20200724_nejman_chess) | Шахматы (1884) | 44 | 9 | Public Domain Mark |
| [`B-001-031-226-ALL`](https://archive.org/details/B-001-031-226-ALL) | Шахматы (журнал) 1975-005; №5 (365) март 1975 (1975) | 37 | 8 | no rights statement |
| [`shakhmaty_v_sssr_1936`](https://archive.org/details/shakhmaty_v_sssr_1936) | Шахматы в СССР 1936 (комплект) (1936) | 40 | 9 | CC BY-NC 4.0 |
| [`shakhmaty_v_sssr_1959`](https://archive.org/details/shakhmaty_v_sssr_1959) | Шахматы в СССР 1959 (комплект) (1959) | 26 | 5 | CC BY-NC 4.0 |

Never trained on. 454 boards from the 22 items below, set `c` in the same
file, chosen without running the reader on them. No version of the reader
has trained on any page of these.

| Item | Title | Boards | Rights as the source states them |
| --- | --- | ---: | --- |
| [forwardchess.com](https://forwardchess.com/sample/40-years-of-friendship%E2%80%93100-games-of-chess) | 40 Years of Friendship - 100 Games of Chess (Forward Chess public… | 20 | © Forward Chess; all rights reserved |
| [`2006700ChessProblems`](https://archive.org/details/2006700ChessProblems) | 700 Chess Problems (2006) | 22 | Public Domain Mark; "free, and may be used by anyone in any way" |
| [`americangrandmasterfourdecadesofchessadventures`](https://archive.org/details/americangrandmasterfourdecadesofchessadventures) | American Grandmaster: Four Decades of Chess Adventures (2007) | 20 | no rights statement |
| [`britishchessmagazine_november2015`](https://archive.org/details/britishchessmagazine_november2015) | British Chess Magazine - November 2015 issue (2015) | 20 | no rights statement |
| [`Chess_Blueprints_Planning_in_the_Middlegame`](https://archive.org/details/Chess_Blueprints_Planning_in_the_Middlegame) | Chess blueprints : planning in the middlegame (2010) | 20 | no rights statement |
| [`chessendgames`](https://archive.org/details/chessendgames) | Chess Endgames - 171 types in 4560 positions (1999) | 20 | no rights statement |
| [`chessendings_essentialknowledge`](https://archive.org/details/chessendings_essentialknowledge) | Chess Endings: Essential Knowledge - The New Algebraic Edition (19… | 20 | no rights statement |
| [`ChessLife200002stripped`](https://archive.org/details/ChessLife200002stripped) | Chess Life 2000 02 (stripped) | 20 | no rights statement |
| [`Chess_Master_at_Any_Age`](https://archive.org/details/Chess_Master_at_Any_Age) | Chess master-- at any age (1994) | 20 | no rights statement |
| [`chessproblemsforsolving`](https://archive.org/details/chessproblemsforsolving) | Chess Problems for Solving (1995) | 21 | no rights statement |
| [`comprehensivechessendings_volume5_rookendings`](https://archive.org/details/comprehensivechessendings_volume5_rookendings) | Comprehensive Chess Endings - Volume 5: Rook Endings (1987) | 22 | no rights statement |
| [`Easy_Guide_to_Chess`](https://archive.org/details/Easy_Guide_to_Chess) | Easy guide to chess (1994) | 21 | no rights statement |
| [`garrykasparovonmygreatpredecessors_part4`](https://archive.org/details/garrykasparovonmygreatpredecessors_part4) | Garry Kasparov on My Great Predecessors - Part IV - A modern histo… | 23 | no rights statement |
| [`Half_a_Century_of_Chess`](https://archive.org/details/Half_a_Century_of_Chess) | Half a century of chess (1996) | 21 | no rights statement |
| [`how-to-reassess-your-chess-fourth-edition`](https://archive.org/details/how-to-reassess-your-chess-fourth-edition) | how-to-reassess-your-chess-fourth-edition (2010) | 20 | no rights statement |
| [`Improve_Your_Chess_Now`](https://archive.org/details/Improve_Your_Chess_Now) | Improve your chess now (1997) | 21 | no rights statement |
| [`Philips_Drew_London_1980`](https://archive.org/details/Philips_Drew_London_1980) | London 1980 : Phillips & Drew Kings Chess Tournament (1981) | 20 | no rights statement |
| [`mikhailbotvinnik_thelifeandgamesofaworldchesschampion`](https://archive.org/details/mikhailbotvinnik_thelifeandgamesofaworldchesschampion) | Mikhail Botvinnik: The Life and Games of a World Chess Champion (2… | 21 | no rights statement |
| [`Simple_Chess_New_Algebraic_Edition`](https://archive.org/details/Simple_Chess_New_Algebraic_Edition) | Simple chess [electronic resource] (2002) | 20 | no rights statement |
| [`What_It_Takes_To_Become_a_Chess_Master`](https://archive.org/details/What_It_Takes_To_Become_a_Chess_Master) | What it takes to become a chess master (2012) | 20 | no rights statement |
| [`B-001-028-059-ALL`](https://archive.org/details/B-001-028-059-ALL) | Шахматы (журнал) 1978-015 (1978) | 20 | no rights statement |
| [`shakhmaty_v_sssr_1979`](https://archive.org/details/shakhmaty_v_sssr_1979) | Шахматы в СССР 1979 (комплект) (1979) | 22 | CC BY-NC 4.0 |

## Fonts

Source: [google/fonts](https://github.com/google/fonts) at commit
`06bfe0d62a98375cb09c942fa18e68bd32cff057`. All are under the SIL Open Font
License 1.1.

| Font | Path in google/fonts |
| --- | --- |
| PT Serif Regular, Bold | `ofl/ptserif` |
| Crimson Text Regular | `ofl/crimsontext` |
| EB Garamond | `ofl/ebgaramond` |
| Libre Baskerville | `ofl/librebaskerville` |
| Arimo | `ofl/arimo` |
| Source Sans 3 | `ofl/sourcesans3` |

## Python packages

| Package | Licence |
| --- | --- |
| python-chess (`chess`) | GPL-3.0-or-later |
| NumPy | BSD-3-Clause |
| OpenCV (`opencv-python-headless`) | Apache-2.0 |
| Pillow | MIT-CMU |
| resvg-py | MIT |
| pytest | MIT |
| PyTorch (`torch`), training only | BSD-3-Clause, with bundled components under Apache-2.0, MIT and similar licences |
| ONNX, training only | Apache-2.0 |
| ONNX Runtime, training only | MIT |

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

BoardNet v5 and v6 are also trained on real board images. None of the images
are stored in this repository; the tools below fetch most of them again.

| Data | Boards | Source | Terms |
| --- | ---: | --- | --- |
| Wikisource diagrams | 306 | English Wikisource page scans of seven books, 1849 to 1921, with the positions volunteers typed in. `tools/fetch_wikisource.py`; rights of each scan are saved in `files.json` | Public-domain scans; transcriptions CC BY-SA 4.0 |
| Internet Archive diagrams | 802 | Page scans of the seventeen items below. `tools/fetch_ia_diagrams.py`; outlines and positions are in [`assets/archive_diagrams.json`](assets/archive_diagrams.json) | As each item states, below |
| More book diagrams | 1,021 | Page scans of the 36 items in the second list below, from BoardNet v6 on. Outlines and positions are in [`assets/book_diagrams.json`](assets/book_diagrams.json); the pages are not fetched by a script | As each item states, below |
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

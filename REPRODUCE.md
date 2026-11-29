# Reproducing the results

Every command and seed used for the models in the [report](REPORT.md).

## What can be reproduced

| | From this repository alone |
| --- | --- |
| Synthetic training and test data | Yes, identical files. Checked by regenerating the first shard of each set. |
| BoardNet v1 (synthetic only) | Yes, to within GPU randomness. |
| The board finder, trained on synthetic scenes only | Yes, to within GPU randomness. |
| The 1,650-board test | Yes. The boards are published as a [release](https://github.com/Dash1971/open-board-scanner/releases/tag/test-boards-v1). |
| BoardNet v2 and v4, and the shipped finder | No. They also train on 438 labelled photos of copyrighted pages, which are private. The commands are below for use with your own photos. |
| BoardNet v5 | No. It also trains on 548 private photos and 28 private screenshots. Its other 1,156 real boards (Wikisource, Internet Archive, Lichess) and all its synthetic data can be fetched or regenerated. |
| BoardNet v6 | No. It trains on everything v5 did and on 793 boards from 36 more books. The labels for those are in [`assets/book_diagrams.json`](assets/book_diagrams.json), but the page images are not published and no script fetches them. |
| BoardNet v7 | No. It trains on everything v6 did and on 2,790 boards from 105 more books. The labels for those are in [`assets/book_diagrams_2.json`](assets/book_diagrams_2.json), but the page images are not published and no script fetches them. |
| Results on real photos and screenshots | No. Those images are private. |
| The typed-book test | Yes. `python tools/fetch_gutenberg_diagrams.py` fetches the scans and the typed positions from Project Gutenberg. |
| The trained models | Published as releases ([models-v4](https://github.com/Dash1971/open-board-scanner/releases/tag/models-v4) with BoardNet v7, [models-v3](https://github.com/Dash1971/open-board-scanner/releases/tag/models-v3) with v6, [models-v2](https://github.com/Dash1971/open-board-scanner/releases/tag/models-v2) with v5, [models-v1](https://github.com/Dash1971/open-board-scanner/releases/tag/models-v1) with v4), so the tests can be run without training. |

Training on a GPU does not give the same weights twice, so expect numbers
close to ours, not equal.

## Setup

Python 3.12. To rebuild v1 to v4, check out the `models-v1` tag first: the
generator has gained new kinds of sample since, so the current code draws
different images from the same seeds. For v5 use the `models-v2` tag, for
v6 the `models-v3` tag and for v7 the `models-v4` tag.

```sh
git checkout models-v1
```

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-train.txt
python tools/fetch_assets.py
```

On an Apple GPU, set these before training:

```sh
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
```

The first models used the eighteen piece sets the project started with:

```sh
FIRST=cburnett,celtic,chessnut,dejavu,fantasy,firi,gnome-fancy,gnome-simple,merida,mpchess,noto-symbols2,papercut,pirouetti,pixel,rhosgfx,skaknew,spatial,totoy
```

`--holdout` keeps fantasy and mpchess out of training data.

## Synthetic data

```sh
# Reader: 48,000 training crops and 3,000 test crops
python -m train.make_crops --seed 2 --count 24000 --holdout --sets $FIRST --out data/crops/train-v1
python -m train.make_crops --seed 1000 --count 3000 --crops 1 --sets $FIRST --out data/crops/test-v1

# Reader: 20,000 more crops in the seventeen sets added for v4
python -m train.make_crops --seed 11 --start 1000000 --count 10000 --crops 2 \
    --sets anarcandy,caliente,california,cardinal,chessboart,dubrovny,fresca,horsey,icpieces,kiwen-suwi,letter,maestro,minimal-warmth,shapes,staunty,tatiana,xkcd \
    --kinds screenshot,screenshot,monitor --out data/crops/train-newsets
mkdir -p data/crops/train-v2
ln -s "$PWD"/data/crops/train-v1/*.np* "$PWD"/data/crops/train-newsets/*.np* data/crops/train-v2/

# Finder: 16,000 training scenes and 800 test scenes
python -m train.make_scenes --seed 5 --count 16000 --holdout --sets $FIRST --out data/scenes/train
python -m train.make_scenes --seed 5000 --count 800 --sets $FIRST --out data/scenes/test
```

## Models

`A` and `B` stand for the two labelled photo sets: a label file made with
the [labelling tools](README.md#labelling-real-photos) and its photo folder.

```sh
# BoardNet v1: synthetic only
python -m train.train --train data/crops/train-v1 --test data/crops/test-v1 --out runs/boardnet-v1 --epochs 10 --batch 32

# BoardNet v2: v1 plus the first photo set
python -m train.finetune --labels A.json --photos A --start runs/boardnet-v1/model.pt \
    --synthetic data/crops/train-v1 --synthetic-test data/crops/test-v1 --steps 1000 --out runs/boardnet-v2
# its held-out tests: one run per source, 800 steps each
python -m train.finetune --labels A.json --photos A --start runs/boardnet-v1/model.pt \
    --synthetic data/crops/train-v1 --steps 800 --test-source "printed book 1" --out runs/held-out-book-1

# BoardNet v4: two rounds, with one fifth of all labelled boards held out
python -m train.finetune --labels A.json --photos A --labels B.json --photos B \
    --start runs/boardnet-v1/model.pt --synthetic data/crops/train-v2 --synthetic-test data/crops/test-v1 \
    --steps 6000 --real-share 0.3 --fold 0 5 --out runs/boardnet-v4-round1
python -m train.finetune --labels A.json --photos A --labels B.json --photos B \
    --start runs/boardnet-v4-round1/model.pt --synthetic data/crops/train-v2 --synthetic-test data/crops/test-v1 \
    --steps 24000 --real-share 0.3 --fold 0 5 --out runs/boardnet-v4
python -m train.export_onnx --checkpoint runs/boardnet-v4/model.pt --data data/crops/test-v1 --out runs/boardnet-v4

# Board finder v1: synthetic scenes plus the first photo set
python -m train.train_finder --scenes data/scenes/train --test data/scenes/test \
    --labels A.json --photos A --steps 6000 --out runs/finder-v1
python -m train.export_finder --checkpoint runs/finder-v1/model.pt --scenes data/scenes/test --out runs/finder-v1
```

### BoardNet v5

Released as `models-v2`. The synthetic crops come from the generator at that tag
with every set in the manifests (`python tools/fetch_assets.py` first):

```sh
python -m train.make_crops --seed 21 --count 60000 --crops 2 --holdout --out data/crops/train-v3
python -m train.make_crops --seed 2100 --count 3000 --crops 1 --out data/crops/test-v3
python -m train.make_crops --seed 31 --start 2000000 --count 3000 --crops 2 \
    --sets fantasy,mpchess,cooke,gioco,monarchy --out data/crops/train-heldsets
python -m train.make_crops --seed 41 --start 3000000 --count 4000 --crops 2 \
    --kinds screenshot,screenshot,monitor --out data/crops/train-screens
python -m train.make_crops --seed 42 --start 4000000 --count 12000 --crops 2 \
    --kinds screenshot,screenshot,monitor --out data/crops/train-screens

# The public Chess Positions boards: 79,939 to train on, 20,061 kept as a test
python tools/fetch_chess_positions.py
python -m train.import_chess_positions --source data/external/chess-positions-full --out data/crops/kaggle
```

`data/crops/train-v5` is a folder of links to every shard of `train-v3`,
`train-newsets`, `train-heldsets`, `train-screens` and
`kaggle/chess-positions-train`. Shard numbers must not clash, so the Chess
Positions shards are linked under numbers from 9000000.

Real boards. Four private photo sets and the private chess.com screenshots
cannot be fetched; the others can:

```sh
python tools/fetch_wikisource.py                                          # Wikisource pages
python tools/wikisource_manifest.py read && python tools/wikisource_manifest.py build   # diagrams matched to positions; doubtful ones are settled by eye in between
python tools/external_labels.py                                           # label files for training
python tools/fetch_ia_diagrams.py fetch                                   # Internet Archive pages
python tools/ia_labels.py restore                                         # their labels, from assets/archive_diagrams.json
```

```sh
# Check run: whole sources held out, and the fifth of the first two photo sets that v4 held out.
# Its synthetic folder was train-v3 plus the first 9,000 Chess Positions crops.
python -m train.finetune --labels A.json --photos A ... --labels data/external/lichess-shots/labels.json --photos data/external/lichess-shots/images \
    --fold 0 5 --fold-sets 2 \
    --test-source "app screenshot 1" --test-source "e-book 9" ... --test-source "e-book 15" \
    --test-source "Staunton, The Chess-Player's Text Book (1849)" --test-source "Capablanca, My Chess Career (1920)" \
    --test-source "chess.com app" --test-source "lichess site" \
    --start runs/boardnet-v4/model.pt --synthetic data/crops/train-v3c --synthetic-test data/crops/test-v3 \
    --steps 30000 --real-share 0.3 --out runs/boardnet-v5-check

# Final run: every real board, the Internet Archive ones included, nothing held out
python -m train.finetune --labels A.json --photos A ... --labels data/external/ia/labels.json --photos data/external/ia \
    --start runs/boardnet-v5-check/model.pt --synthetic data/crops/train-v5 \
    --steps 30000 --real-share 0.3 --out runs/boardnet-v5
python -m train.export_onnx --checkpoint runs/boardnet-v5/model.pt --data data/crops/test-v3 --out runs/boardnet-v5

# Every test in one file
python -m train.scoreboard --name boardnet-v5 --finder runs/finder-v1/boardfinder-int8.onnx --reader runs/boardnet-v5/boardnet-int8.onnx
```

The final run needs about 2.5 GB of memory and 85 minutes on a MacBook Air.
On a 16 GB machine set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.3` and
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.2` first. A checkpoint is saved at every
evaluation.

### BoardNet v6

Released as `models-v3`. It starts from v5 and adds two things.

Synthetic book diagrams with teaching marks (arrows, crosses, rings, shading,
letters, ghost pieces) drawn on them:

```sh
python -m train.make_crops --seed 51 --start 5000000 --count 8000 --crops 2 \
    --kinds book,ebook --marks 1.0 --out data/crops/train-marks
```

`data/crops/train-v6` is a folder of links to every shard of `train-v5` and
`train-marks`.

Boards from 36 more books. Their labels are in the repository; the pages are
not. All but seven have to be rendered from each item's PDF, as
[`tools/book_labels.py`](tools/book_labels.py) describes; the seven are
browser captures of publishers' previews:

```sh
python tools/book_labels.py restore      # data/external/books/labels.json, labels-marks.json, held-back.json
```

One run, with about a fifth of each new book's boards held back as the test:

```sh
python -m train.finetune --labels A.json --photos A ... --labels data/external/ia/labels.json --photos data/external/ia \
    --labels data/external/books/labels.json --photos data/external/books \
    --labels data/external/books/labels-marks.json --photos data/external/books \
    --test-photos data/external/books/held-back.json \
    --start runs/boardnet-v5/model.pt --compare runs/boardnet-v5/model.pt --compare runs/boardnet-v4/model.pt \
    --synthetic data/crops/train-v6 --steps 30000 --real-share 0.3 --out runs/boardnet-v6
python -m train.export_onnx --checkpoint runs/boardnet-v6/model.pt --data data/crops/test-v3 --out runs/boardnet-v6
python -m train.scoreboard --name boardnet-v6 --finder runs/finder-v1/boardfinder-int8.onnx --reader runs/boardnet-v6/boardnet-int8.onnx
```

The label files before the two new ones are the eight that v5's final run
used. The run took 93 minutes on a MacBook Air and 5.2 GB of memory at its
peak, with `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.2` and
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.15`.

### BoardNet v7

Released as `models-v4`. It starts from v6 and adds boards from 105 more
books and magazines; the synthetic data is unchanged. The labels are in the
repository and the pages are not, as for v6:

```sh
python tools/book_labels_2.py restore    # data/external/books2/{fresh,a,b,c}/labels.json, held-back.json, test-photos.json
```

Each set's pages go in `data/external/books2/<set>/pages/`. One run, with
about a fifth of each new book's boards and all of set `c` kept out of
training as tests:

```sh
python -m train.finetune --labels A.json --photos A ... \
    --labels data/external/books/labels.json --photos data/external/books \
    --labels data/external/books/labels-marks.json --photos data/external/books \
    --labels data/external/books2/fresh/labels.json --photos data/external/books2/fresh \
    --labels data/external/books2/a/labels.json --photos data/external/books2/a \
    --labels data/external/books2/b/labels.json --photos data/external/books2/b \
    --labels data/external/books2/c/labels.json --photos data/external/books2/c \
    --test-photos data/external/books2/test-photos.json \
    --start runs/boardnet-v6/model.pt --compare runs/boardnet-v6/model.pt --compare runs/boardnet-v5/model.pt \
    --synthetic data/crops/train-v6 --kept-side 288 --steps 30000 --real-share 0.45 --out runs/boardnet-v7
python -m train.export_onnx --checkpoint runs/boardnet-v7/model.pt --data data/crops/test-v3 --out runs/boardnet-v7
python tools/fetch_gutenberg_diagrams.py
python -m train.scoreboard --name boardnet-v7 --finder runs/finder-v1/boardfinder-int8.onnx --reader runs/boardnet-v7/boardnet-int8.onnx
```

The label files before the four new ones are the ten that v6's run used.
`--real-share 0.45` puts 14 real boards and 18 synthetic ones in each step.
A first run at 0.3, as v6 used, read 11 fewer boards than v6 on the three
older book tests (wikisource, archive scans, new books); with 0.45 that loss
is 3. The run took 113 minutes on a MacBook
Air and 5.9 GB of memory at its peak, with
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.15` and
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.1`.

A reader with a 384-pixel input (`--side 384`) was tried on v6's data and
dropped: 211 of the 228 held-back boards at four turns in the run's own
scoring, against 209 for v6 by the same measure. That was too small a gain
to change the input size.

Leave out `--labels` and `--photos` to train the finder on synthetic scenes
only. The finder's held-out test in the README used
`--test-source "printed book 3" --test-source "e-book 1" --steps 8000`.

All seeds are the default, 0.

BoardNet v0 came from an earlier generator. To rebuild it, check out commit
`275f871` and follow the commands in that version's README.

## Tests

```sh
# Photo in, position out, on labelled photos held out of training
python -m train.evaluate_scan --finder runs/finder-v1/boardfinder-int8.onnx --reader runs/boardnet-v4/boardnet-int8.onnx \
    --labels A.json --photos A --labels B.json --photos B --fold 0 5

# The 1,650 rendered boards: unzip the release file into data/external/ first
python -m train.evaluate_renders --data data/external/chess-piece-sets-33x50 \
    --finder runs/finder-v1/boardfinder-int8.onnx --reader runs/boardnet-v4/boardnet-int8.onnx

# The comparison with ChessQ, Fenshot and Fenify for models-v1
python tools/compare_models.py --others data/external/others --renders data/external/chess-piece-sets-33x50 \
    --labels A.json --photos A --labels B.json --photos B --fold 0 5 --out results/comparison

# The same for models-v3, on the new books and the rendered boards, then the report's charts
python tools/compare_models.py --others data/external/others \
    --reader runs/boardnet-v6/boardnet-int8.onnx \
    --also open-board-scanner-v5=runs/boardnet-v5/boardnet-int8.onnx --also open-board-scanner-v4=runs/boardnet-v4/boardnet-int8.onnx \
    --extra new_books data/external/books/labels.json data/external/books \
    --extra new_books_marked data/external/books/labels-marks.json data/external/books \
    --held-back data/external/books/held-back.json --around-board 0.25 \
    --renders data/external/chess-piece-sets-33x50 --out results/comparison-v3

# The same for models-v4, on every book diagram kept out of training and the rendered boards, then the report's charts
python tools/compare_models.py --others data/external/others \
    --reader runs/boardnet-v7/boardnet-int8.onnx \
    --also open-board-scanner-v6=runs/boardnet-v6/boardnet-int8.onnx --also open-board-scanner-v5=runs/boardnet-v5/boardnet-int8.onnx \
    --also open-board-scanner-v4=runs/boardnet-v4/boardnet-int8.onnx \
    --extra unseen_books data/external/books2/c/labels.json data/external/books2/c \
    --extra more_books_a data/external/books2/a/labels.json data/external/books2/a \
    --extra more_books_fresh data/external/books2/fresh/labels.json data/external/books2/fresh \
    --extra more_books_marked data/external/books2/b/labels.json data/external/books2/b \
    --extra new_books data/external/books/labels.json data/external/books \
    --extra new_books_marked data/external/books/labels-marks.json data/external/books \
    --held-back data/external/books/held-back.json data/external/books2/held-back.json --tests-only --around-board 0.25 \
    --renders data/external/chess-piece-sets-33x50 --out results/comparison-v4
python tools/make_report_figures.py
```

The other projects' model files go in `data/external/others/`. Their sources
and checksums are in the
[earlier study](https://github.com/Dash1971/mobile-maia-research/blob/main/studies/offline-board-recognition-2026-11-13/data/source-pins.json)
and its `data/chessq/model-pins.json`; the file names expected are listed at
the top of `tools/compare_models.py`.

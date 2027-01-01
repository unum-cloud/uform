# Datasets

UForm trains from public corpora across text, images, video, audio, 3D, and robotics.
Every corpus is referenced by name through the mixture JSONs under `scripts/mixtures/`, the language-neutral column contract read by both the Python acquisition and the C++ trainer, parsed on this side by `scripts/datasets/mixtures.py`; run `uv run scripts/datasets/list_registry.py` for the live name-to-glob-to-mixture mapping.
This page is the modality-organized catalog of what those names point to, including the corpora staged for upcoming tiers.

A checkbox marks whether the repository already has parsing code for the dataset: ✔ a mixture entry with a working downloader and a modality loader, 🔜 planned but not parseable yet — a wishlist row awaiting a downloader or loader, or a corpus not yet added.
The format reads `downloaded → stored`; every corpus is converted on download into the same GPU-friendly parquet that cuDF reads zero-copy, so the stored form is always `parquet`.
`Epochs` is the cap that `omni_contrastive.json` sets on the corpus, the most times a run shows each of its rows on average, and a dash marks a corpus that the mixture does not read.
A section of two or three corpora is a list, where each entry reads `corpus: role; format; coverage; epochs`.

## Corpus Staging

The tables below list what _exists_; this section is how a balanced slice of it lands on disk.
The host data root comes from the `UFORM_DATA_ROOT` env var, falling back to the repository's own `data/` tree.
The declarative plan lives in `scripts/datasets/acquire_manifest.py` — one `StagingRow` per dataset, grouped into four modalities (text / image / video / audio).
Sizing is disk-aware: `resolve_budget_gigabytes` derives one total budget (`--budget-gb` > `$UFORM_DATA_BUDGET_GB` > free disk × `SAFETY_MARGIN`), `MODALITY_WEIGHTS` splits it across modalities (cross-modal video / image lead, text stays substantial, audio is thinnest), and `allocate_targets` water-fills each modality's share across its growable rows.
`scripts/datasets/acquire_corpus.py` reads that manifest and, per row, runs that row's `download_command` — a `uv run scripts/datasets/download_<name>.py` invocation that pulls and repacks each assigned shard to parquet in one pass.
`--dry-run` prints the exact commands and a per-modality balance table without downloading anything.

```sh
uv run scripts/datasets/acquire_corpus.py --dry-run                  # plan + balance table (auto-detect budget)
uv run scripts/datasets/acquire_corpus.py --dry-run --budget-gb 6000 # pin a 6 TB budget, reproducible plan
uv run scripts/datasets/acquire_corpus.py --modality all             # stage everything for real (resumable)
```

__Budgets and the cap vocabulary.__
No source is pulled whole; the allocator's per-dataset GB target converts to one uniform cap flag.
`--fraction F` (a leading `units × f` slice) and `--max-shards N` compose with the tighter one winning (`acquire_shared.cap_shards`); `--max-clips N` is the clip-native spelling for the YouTube-fetch datasets; and `--index-cap N` (`$UFORM_INDEX_CAP`) bounds how many windows an unbounded clip index even enumerates — distinct from the fetch cap, so `--fraction` / `--max-clips` lower the fetch below it, never above.
`--fanout N` on the clip fetchers is a parallelism knob, not a cap; the record repacker of Enron caps by `--max-records N`.
A downloader caps _before_ transfer: it enumerates the sorted upstream shard list and keeps only the leading slice, so a fraction never downloads-then-deletes.

__Lifecycle: acquire → repack → clean.__
Some corpora arrive in the mixture's parquet schema and are usable immediately (COCO); others arrive as raw shards and need a one-time repack to parquet, which the shared `acquire()` helper does inline per shard, dispatching on the downloader's `source_kind`.
WebDataset tars are muxed to parquet by the `webdataset` source kind (CC-12M, LAION-CC3M, Panda-70M), Kinetics-400 by its media-fetch downloader (joined to `annotations/train.csv`), zstd text shards by the `text_jsonl` source kind, and HuggingFace parquet snapshots — peS2o among them — by the `hf_snapshot` source kind with a column projection.
Each path writes into a rank-private scratch, commits through an atomic rename, and drops the raw shard after a verified parquet write, so a repack is disk-neutral-to-positive and resumable.
`clean_media_shards.py` is an optional later pass that decode-verifies media and drops corrupt rows into a parallel `*_clean` tree.

__Acquisition CLI.__
Each dataset has its own thin script: `uv run scripts/datasets/download_<name>.py [--fraction F | --max-shards N]` calls the shared `acquire()` helper with that dataset's source constants and an optional `_transform`, which dispatches on `source_kind` and writes canonical parquet under `UFORM_DATA_ROOT/<out_name>` (falling back to the repository's `data/`); a handful of corpora that don't fit the single-repo-per-shard model (YouTube fetch, TSV/CSV, multi-repo, the generic `text_pairs.py`) keep a full bespoke downloader instead.
It is single-threaded and rank-aware.
`scripts/slurm/acquire.sbatch` is a thin launcher over `scripts/datasets/acquire_corpus.py`: it grabs every idle node, spawns one worker per GPU (acquisition is CPU/IO — the GPUs go unused, the count is just a hardware-matched fan-out), splits each node's cores evenly among its workers, and runs the driver once per worker.
Each worker reads its rank/world (`$SLURM_PROCID` / `$SLURM_NTASKS` via `scripts/datasets/sharding.py`) and stages exactly its share: _shardable_ datasets (the `acquire` / `acquire_clips` downloaders, including the YouTube fetchers) run on every worker and stride `shards[rank::world]` internally, while _whole-dataset_ ones that can't sub-shard (single-file TSV/CSV repackers, multi-repo, the generic `text_pairs.py`) are assigned one-per-worker by `row_index % world`.
The disk budget flows from `acquire_manifest` (`--budget-gb` / `$UFORM_DATA_BUDGET_GB` / free-disk), so each dataset's cap is the multimodal-first allocation, not a flat fraction.
Completion is the per-shard atomic rename, so the run is idempotent and requeue-safe: re-submit to fill gaps, raise the node range to add workers, nothing coordinates.
A single-machine `uv run scripts/datasets/acquire_corpus.py --modality all` is the identical code path with no Slurm env (`world = 1`, pulls everything).

__Disk runbook.__
The data root is typically a large scratch volume; keep headroom.
Over-pulls are trimmed by deleting the unwanted split or shards (`snapshot_download` only adds, never removes).
Audio is intentionally the thinnest modality (`MODALITY_WEIGHTS` gives it the smallest share).

## Source Fetching

A dataset with a Rust file in `scripts/datasets/` is fetched by `fetch_downloads_by_ranges`, and one with a `download_<name>.py` by that script.
The Rust file says what the dataset is, names its hub repository or address, its revision and the globs of the files to take, and holds the reader that packs it.
`fetch_downloads_by_ranges source <name>` downloads and checks those files, then prints the command that packs each set, or that the files are read as fetched.

```sh
cargo run --release --bin fetch_downloads_by_ranges -- source nexar --output downloads
cargo run --release --bin fetch_downloads_by_ranges -- hub HuggingFaceFW/fineweb-2 --patterns 'data/deu_Latn/train/*.parquet' --files 4 --output downloads
cargo run --release --bin fetch_downloads_by_ranges -- --threads 6 source stackoverflow --output downloads
cargo run --release --bin fetch_downloads_by_ranges -- url https://example.org/archive.7z --size 1234 --sha256 <64 digits> --output downloads/example.org
cargo run --release --bin fetch_downloads_by_ranges -- sample --shaped 'shaped/*.parquet' --source 'source/*.parquet' --join url --compare text
```

__Address lists.__
A dataset may name a list of addresses, which its file reads out of its download.
`source <name>` reads each address in one reply, as far as the dataset's wanted detail reaches, and closes it there.
A picture is read whole, since the first scans of a progressive JPEG alone are too coarse, and a file above the dataset's bytes is refused.
A film or a recording is read to the share of its bytes that the wanted seconds are of its length, and a quarter more.
A host is asked on at most the connections the dataset allows it, and a host that renders at a size is asked for the size wanted.
The files land in `<download>/fetched/`, in a `.tar` beside a table of every address tried and what came of it, and a rerun asks only for what was never asked.
`--failed-again` asks for the failed ones too.
`--connections N` is how many addresses are read at once, each on a thread that sleeps on its socket, apart from the `--threads` that hash and write the other sources.
`--addresses N` takes about N of the list, spread evenly over it, and `--bytes 80G` ends a run once it has fetched that much.
A host that fails three times in a row is left for the next run.
`WIKIMEDIA_CONTACT`, when set, is sent to `upload.wikimedia.org` alone and over HTTPS, and addresses of that host are refused without it.

__Where files land.__
A hub dataset lands in `<output>/<owner>--<name>`, the folder that `pairs` and `pictures` read as `--sources`, and a file at an address lands in the folder that its dataset's file or `--output` names.
The revision is resolved to a commit first, and every file is listed and fetched at that commit, which the run prints.
Globs choose the paths, one after `!` leaves paths out, and `--files N` takes the first N matches in the order of their paths.
With `--bytes`, as `1500M`, `hub` takes the matching files in an order drawn by the hash of their paths until they hold that many bytes, so the same files come again.
`fetch_downloads_by_ranges rows --rows N` draws row groups of a hub dataset's Parquet files by the hash of their places until they hold N rows, and writes one column of them.

__How files are checked.__
Every worker fetches ranges of 64 MiB at once, each written into `<file>.part` where it belongs.
A journal beside the part lists its finished ranges and the version of the file, so a rerun asks only for what is missing and never resumes another version.
A finished part is hashed with SHA-256 once and named only if its digest is the one the source names: the hub's `lfs.oid`, or `--sha256` for an address.
A part whose digest differs is never named, and its journal is dropped, so the next run fetches it whole.
Small hub files outside LFS, and addresses without a published SHA-256 such as archive.org's, are checked by size.
Every named file gets a `<file>.sha256` beside it, which `sha256sum -c` reads.
A file already at its path at the right size without that record is hashed instead of fetched when the source names a digest, and is recorded only if the two match; otherwise it is refused and left as it is.

__Running beside training.__
`--rate 200M` holds what all workers receive together to 200 MB/s, so that a fetch leaves a training run its network.
The rate is split evenly among the workers that have ranges to fetch, and each paces its own share, so the last few ranges of a run arrive below it.
`HF_TOKEN`, when set, is sent to the hub alone, for gated datasets, and is never printed.
Every run ends with a footprint line: peak memory, bytes read and written, and seconds.

__Sampled content.__
`sample` draws rows of a shaped copy by the hash of their join value, finds the same rows in its source, and fails if more than 1% of them are damaged.
A row is damaged when it keeps under 98% of its source's letters, or when no run of its folded letters is 95% of the shorter text.
A shaped set is sampled against its source before it is written to the bucket.

__Adding a dataset.__
Write `scripts/datasets/<name>.rs` with the description, the sources and the reader, and add its module and its line in `DATASETS` to `scripts/datasets/mod.rs`.
A test fails when a file is missing there, or when its name is not the dataset's with `-` as `_`.

## Bucket Layout

Published sets live in one bucket, and a run reads its training shards there through a read-only mount.
Every dataset has a card at `<dataset>/README.md`.
Every shard has the path `<dataset>/<release>/<split>/<subset>-<shard>.{parquet,tar}`, part by part:

- __Dataset__, as `coco-captions`: one source, with its card beside its releases.
- __Release__, as `v4`: whole by itself, and its row order never changes.
- __Split__, one of `train`, `test`, `source` and `annotations`: training reads only `train`.
  `source` holds what came with the set and the lists of rows changed since, and `annotations` what was computed about its rows, as embeddings.
- __Subset__, as `en`, `captioned` or `all`: what the balance across a dataset draws by.
- __Shard__, five digits as `00017`: a `.tar` and a `.parquet` of one name belong together.

A subset is named by what its rows share:

- A language, as `en` or `ceb`: two letters, or three where none exist.
- A class, as `captioned` or `human`.
- `all`, where a dataset has neither.
- `frozen`, only under `test`: the exact items the scores use.
- `excluded` and `excluded-overlap-<subset>`, only under `test`: rows withheld because a test holds the same item.

While no run reads a release, rows may be withheld from it, columns added, and texts corrected or translated anew.
Each such change is recorded on the card and under the release's `source/`.

A glob names one release, as in `data/mmarco/v4/train/*.parquet`, so a new release never joins a mixture by itself.
A row that matches a test never stays under `train`, because nothing stands between the bucket and a batch.
A card lists the releases whose rows were compared with the tests under `checked` in its front matter.
`mixtures.py` refuses a glob over several releases, and one of a release that the card under `data/` does not list; run `uv run scripts/datasets/test_mixtures.py` where a run will read its data.

## Row Identity

Every training shard names its rows in two `fixed_size_binary[16]` columns, `item` and `source`, and neither is ever null.
Rows with the same `item` show the same thing, and rows with the same `source` come from one original.
Training relates rows by these two columns alone.

A name is a UUID of version 8, made from the first 16 bytes of the SHA-256 of a kind, a zero byte and some bytes:

| Row                         | `item`                                      | `source`                     |
| --------------------------- | ------------------------------------------- | ---------------------------- |
| Picture                     | `file`, the file's hash                     | The same as `item`           |
| Video clip                  | `clip`, the film's hash and the start       | `file`, the film's hash      |
| Whole film                  | `clip`, the film's hash and a start of 0    | `file`, the film's hash      |
| Whole film, named in `film` | `clip`, the film's hash and a start of 0    | `film`, the text in `film`   |
| Recording                   | `file`, the recording's bytes               | The same as `item`           |
| Question and passage, code  | `text`, the passage or function             | The same as `item`           |
| Choice question             | `text`, the whole question with its options | `text`, its state            |
| Choice question, XNLI       | `text`, the whole question with its options | `text`, the English premise  |
| Sentence pair               | `text`, the English sentence                | The same as `item`           |
| Translated passage          | `text`, its own text                        | `text`, the original passage |

A hash is the SHA-256 of the original file, its 32 bytes before any re-encoding.
A shard whose pictures lie in a `.tar`, or whose clips were cut from a film that `key` names, gets its names when it is packed, and `rewrite_bucket_shards write` refuses one that has none.
A row that has names keeps them, and they are never computed again.
A picture fetched by its address is named by the SHA-256 its source publishes of the file, and by that of the bytes fetched where the source publishes none.
A start is in whole milliseconds, rounded to the nearest with halves up, printed in decimal after a zero byte.
The columns of a shard decide its form, never its path, so a shard that a builder has just written and its copy in a bucket give a row the same names.

Wikipedia rows are the exception, since `pack_downloads_into_shards wikipedia` names them from the article's own identifiers: a section by its article and place, a lead or a set of link words by the article's subject.

The builders name a shard before they commit it, so they need `cargo`, CMake and a C++ compiler: the `webdataset` source kind, which stages CC-12M, LAION-CC3M and Panda-70M, the downloaders of Kinetics-400, DiDeMo and MSR-VTT, and `repack_webdataset_to_parquet.py`.
Panda-70M ships no hash of the films its clips were cut from, so its builder writes their names, the part of `key` before the last dot, into a column `film`.
The tool takes `source` from `film` where a shard has it, and reads no `video_id`.
In the video sets, the text column with the corpus name is `corpus`; it was called `source` before these columns existed.

## Corpus Tools

The Rust tools in this folder build training shards, check them against the frozen tests and name their rows.
They are one package, `corpus-tools`, and each is a binary of it, run from `scripts/`:

```sh
cargo run --release --bin fetch_downloads_by_ranges -- source stackoverflow --output downloads
cargo run --release --bin rewrite_bucket_shards -- write --input corpus --output named --state state --cuts matches/mr-tydi.tsv
cargo run --release --bin rekey_bucket_shards_by_sha256 -- coco-captions/v4 --input corpus --output rekeyed --state rekey-state --lists matches/coco.tsv
cargo run --release --bin check_shards_against_tests -- text 'mr-tydi/**/*.parquet' --root corpus --evals evals --miracl-sources miracl --output matches --record overlap-keys.tsv
cargo run --release --bin check_shards_against_tests -- pictures 'open-images/*/train/*.parquet' --root corpus --tests evals/flickr30k --output matches --record overlap-keys.tsv
cargo run --release --bin check_shards_against_tests -- keys 'docci/v4/train/*.parquet' 'docci/v4/test/*.parquet' --root corpus --output matches
cargo run --release --bin pack_downloads_into_shards -- wikipedia export --source wiki --exclude held-out.tsv --out-root corpus --scratch scratch
cargo run --release --bin pack_downloads_into_shards -- pairs stackexchange stackoverflow --sources downloads --output corpus --scratch scratch
cargo run --release --bin pack_downloads_into_shards -- pictures fireviewer --sources downloads --output corpus
cargo run --release --bin pack_downloads_into_shards -- clips write mevid --sources downloads/mevid --output corpus --state state --scratch scratch
cargo run --release --bin check_shards_against_tests -- profile 'corpus/coco-captions/v4/train/*.parquet' --columns captions
```

The first build needs CMake, a C++ compiler and `cargo`.

`fetch_downloads_by_ranges` downloads the sources and checks them, as [Source Fetching](#source-fetching) describes.

`rewrite_bucket_shards` changes shards where they are, through two verbs, and lists copies through a third.
`rewrite_bucket_shards write` adds the columns `item` and `source` to finished shards and leaves their other bytes as they are.
`rewrite_bucket_shards plan` reads the lists and names the rows as `write` does, prints what `write` would change, and writes nothing to the store.
`--threads` sets how many shards it handles at once, by default one for each core it may use.
With `--shard` it names one new shard where it is, which is how the builders call it.
It can also withhold the rows that a list names, which go to a shard of excluded rows beside the dataset's tests.
With `--captions` it removes listed captions, each with its language, from rows that stay.
With `--new-captions` it writes new translations, each in place of every caption that its row has in that language, whichever model made it.
The list is a Parquet file with the columns `shard`, `row`, `key`, `row_sha256`, `model`, `language` and `text`.
A shard without the model's two columns gets them, which gives each of its rows a new fingerprint, so read those again for a later list.
A text in the wrong script or with an HTML reference is not written: `refused.tsv` in the state folder lists it, and its row keeps what it had.
With `--new-columns` it appends the columns of each list to the shards that the list names, behind their old bytes.
A list is a Parquet file with the columns `shard`, `row` and `row_sha256`, and every other column is one to add, of any type.
A row that no list names gets an empty list in a column of lists, as the translators' columns have, and a null in any other.
A shard that has a column of that name already is refused, unless `--existing replace` writes the listed column in its place.
Its rows get new fingerprints either way, so read those again for a later list.
With `--read-references` it reads HTML references in the captions of pictures, films and sounds, so `d&#39;un` becomes `d'un`.
Texts are read in the columns that follow their release, as in `mmarco/v2:query,positive,negative`, or in every release in those that the option gives, as in `--read-references=query,positive`.
A row whose name was made of a text that changed gets a new `item`, and each row whose `source` was the old one follows it.
A translation and its English passage are in different shards, so a run that leaves out a shard of a release, or in which a `source` names no row, is refused before it writes.
The state folder keeps the names that changed, in `renamed.tsv`; use the same folder to continue a run, or to run again once a language is added.
It refuses a listed row that has changed since the list was made.
It also refuses to cut a shard whose rows list others by their position, in `partner_rows` or `negative_indices`, since a cut would shift them.

`rewrite_bucket_shards list-copies` makes the lists that leave one row for each `item` across the releases it is given, and writes nothing to the store.
The first row of an item stays, in the order of the releases given, then of the shards and of the rows, so give smaller sets first.
What people wrote of a copy, its captions and labels, joins the row that stays, except a text that differs only in case or outer spaces.
What a model wrote moves only to a row that has none, and a wrong caption or label only while no text of the row says the same.
A copy is listed in `copies.tsv` only once the row that stays holds all this, so write the lists under `columns`, list again, and then cut.
Each of the two writes needs its own state folder, since a shard that one pass wrote is finished for a later one in the same folder.
A shard with nothing but copies goes into `emptied.tsv` instead, as no cut can empty a shard.
Rows that others list by their position, and those under `test`, take no part.

```sh
cargo run --release --bin rewrite_bucket_shards -- list-copies --input corpus --output corpus --lists copies vrsbench/v4 dota/v4
find copies/columns -name '*.parquet' | xargs cargo run --release --bin rewrite_bucket_shards -- write --input corpus --output corpus --state state-texts --existing replace --new-columns
cargo run --release --bin rewrite_bucket_shards -- list-copies --input corpus --output corpus --lists copies-again vrsbench/v4 dota/v4
cargo run --release --bin rewrite_bucket_shards -- write --input corpus --output corpus --state state-cuts --copies copies-again/copies.tsv
```

`rekey_bucket_shards_by_sha256` names every member of a shard by the SHA-256 of its stored bytes, and changes nothing else.
It renames only the 512-byte headers of a `.tar`, proves the new archive with another parser, and writes the Parquet file again with `key` as 32 bytes and its other chunks copied byte for byte.
Before the first shard of a dataset is replaced, its old keys are checked against `v1`, and every row that `--lists` names is found by them.
With `--lists`, give whole releases, as `coco-captions/v4`, since a row in a split left out would seem gone.
Once the dataset's shards are replaced, each list is written again under `lists` in the state folder with the shard, row and new key of each row it names, and one given as `s3://<bucket>/<key>` is replaced in the store once its new bytes read back as they should.
A list names its rows by `shard`, or `name` where it has no `shard`, and `row`, by `shard` and `key`, or by the old `key` alone, with `row_sha256` or without, as a tab-separated file with a header or as Parquet.
Each list is read once, and its lines are sorted by the dataset they name, so a dataset that no line names and whose shards the journal holds is only listed.
A list replaced in the store that the journal holds as it stands is not read again, and a line that already holds a new key is refused.
`--rate` caps the bytes a second in each direction, which the workers share equally, as they share the 32 requests that may be under way at once.
Each worker holds one whole shard twice, its archive and Parquet files, so the shards take up to twice the largest one times `--threads`.
`--memory`, as `200G`, caps that part: a dataset gets only as many workers as fit by its largest unfinished shard, and one whose largest shard does not fit twice is refused before any of it is read.
Beside the shards, the process holds every list not yet written, the names of the rows those lists name, and the journal's lines of the datasets still to come.
While a dataset that a list may name is rekeyed, it also holds two copies of each of the dataset's old keys, some 60 bytes a row.

`rewrite_bucket_shards write` and `rekey_bucket_shards_by_sha256` keep a journal in the state folder, with a line for each object right after it is replaced.
A rerun skips the objects it lists where the store replaces what it reads: by their ETags in a bucket, and in a folder given as both `--input` and `--output`, `rewrite_bucket_shards` by their keys and `rekey_bucket_shards_by_sha256` by the checksums of their bytes.
Each refuses a state folder that the other keeps, so give each its own.

| Before                                | After                                             |
| ------------------------------------- | ------------------------------------------------- |
| `identities --dry-run …`              | `rewrite_bucket_shards plan …`                    |
| `identities …`                        | `rewrite_bucket_shards write …`                   |
| `identities --jobs 16 …`              | `rewrite_bucket_shards write --threads 16 …`      |
| `identities --character-references …` | `rewrite_bucket_shards write --read-references …` |

`check_shards_against_tests` lists the training rows that hold a part of a frozen test, for `rewrite_bucket_shards` to withhold, and profiles the texts of shards.
Its verb `text` compares texts, `pictures` compares pictures, and `keys` compares the keys of pictures within one dataset.
`--threads` sets how many workers these three run, by default one for each core it may use.
`text` reads HTML references in rows and tests, so `A&amp;M` in one matches `A&M` in the other.
Its `rare/` lists hold more rows to withhold: a short test sentence inside a longer text, the docstring of a test function, or a copy with other numbers, if the test text is in at most 30 rows.
The rows are counted over every list in the output folder, so check all datasets into one folder before `rare/` is used.
With `--record`, `text` and `pictures` add each dataset's rows to cut to the end of the record of all rows found so far, before the dataset's list marks it done, and never change a line of the record.
The verb `record` adds lists that exist already, as `check_shards_against_tests record overlap-keys.tsv matches/mr-tydi.tsv` does.
`pictures` finds a picture that was resized, encoded again or lightly cropped, but not one that is mirrored, rotated or cropped by about 15% on each side.
`keys` misses a picture that was encoded again, as its key is another one.
The verb `profile` prints what the text columns of some shards hold, as a proposal of a dataset needs.
For each column, or each one that `--columns` names, it gives the bytes of a text as mean, deviation, minimum and maximum, the share of distinct texts, the ten most repeated and ten drawn at random.
It also gives the unigram entropy of the bytes in nats and in bits, the least loss a model reaches that knows only how often each byte comes.
A column of lists is read as the texts the lists hold.
Distinct texts are kept whole for the count, so a column of long texts takes about their size in memory.

| Before            | After                                                                                    |
| ----------------- | ---------------------------------------------------------------------------------------- |
| `overlap-check …` | `check_shards_against_tests text …`                                                      |
| `picture-check …` | `check_shards_against_tests pictures …`                                                  |
| `key-check …`     | `check_shards_against_tests keys …`                                                      |
| `append-keys …`   | `check_shards_against_tests record …`, or `--record …` on the check that writes the list |

The new forms in full:

```sh
cargo run --release --bin check_shards_against_tests -- text 'mr-tydi/**/*.parquet' --root corpus --evals evals --miracl-sources miracl --output matches
cargo run --release --bin check_shards_against_tests -- pictures 'open-images/*/train/*.parquet' --root corpus --tests evals/flickr30k --output matches
cargo run --release --bin check_shards_against_tests -- keys 'docci/v1/train/*.parquet' 'docci/v1/test/*.parquet' --root corpus --output matches
cargo run --release --bin check_shards_against_tests -- record overlap-keys.tsv matches/mr-tydi.tsv
cargo run --release --bin check_shards_against_tests -- profile 'corpus/coco-captions/v4/train/*.parquet' --columns captions
```

`translate_captions_and_texts` writes the tables of captions that the translator reads, and its verb `request` turns a list of rows into them.
A list names each row by `shard`, `row` and `key`; `first_step` puts the rows that training needs first at the start.
A key may be the 32 bytes of a SHA-256 or the older text, and a listed row whose shard holds another key at its place is counted and gets no request.
A table holds the shard in `name` and its count of rows in `rows`, then the `row`, its 32-byte `key`, the `language` and the `text`, so the translator joins its texts back by shard, row and language.
A row of a shard whose keys are not yet 32 bytes is refused.
A row without `key` is named by its `item`, as a recording is.
Each language names the translator that writes it, an optional second one and whether it may reason, and a request carries these and the start of the row's long description.
A row asks again for each language that only another translator wrote, and for new languages until it has two, drawn from its key.
`--languages` asks for the same languages in every listed row.
A picture gives its short English originals, or else the first sentence of its description.
A clip gives its short English captions, or else the first sentence of a long one.
A row without a usable English caption gets no translation, and the run counts such rows by dataset and reason.
`--without` names the languages that stay with the translator they have.

Its verb `write-back` turns the tables that the translator finished into the two lists that `rewrite_bucket_shards write` reads, and writes nothing to the store.
It reads the tables of one part, as `ready/third/*/*.parquet`, with `name`, `rows`, `row`, `key`, `language`, `text` and `translator`, and names their shards in `v4` where they still say `v1`.
Each text is held against its row in the shard under `--root`, and takes that row's fingerprint as `row_sha256`.
It writes the texts for `--new-captions` to `new-captions-<part>.parquet`, and the captions for `--captions` to `remove-<part>.tsv`.
A caption of a `--remove` list goes into the second only if its `part` is one that `--stored` names and its row holds it, under the model whose columns hold it.
A `--leave-out` list leaves texts out of the write by shard, row and language, and a text that a `--skipped` list names stops the run before anything is written.
A text of a translator that is not its language's, or a row with two texts in one language, stops the run as well.
A text whose row has another key or whose shard has another count of rows is refused, and so is a caption to remove that its row does not hold.
Each refused line goes to the `.refused.tsv` beside its list, and the run prints a line for each table and each list with what it read, left out, listed, removed and refused.

Its verb `send` posts the requests of one translator to a host, a caption a call, and writes the finished tables.
The address and the key come from `TRANSLATION_HOST_ADDRESS` and `TRANSLATION_HOST_KEY`.
No call is made that could pass `--most-dollars`, and a stopped run goes on by the same command without paying for an answer twice.
`--most-dollars` counts one run alone, so a rerun is given what is left.

| Before                   | After                                    |
| ------------------------ | ---------------------------------------- |
| `request-translations …` | `translate_captions_and_texts request …` |

The new forms in full:

```sh
cargo run --release --bin translate_captions_and_texts -- request rows.parquet --root corpus --output requests
cargo run --release --bin translate_captions_and_texts -- write-back --tables 'ready/third/*/*.parquet' --root bucket --leave-out article-zh.parquet --skipped captions-skipped-zh-clips.parquet --remove article-zh.parquet --stored first second --output lists
```

`caption_media_and_check_negatives` asks a model that describes media about listed rows, and turns its answers into lists that `rewrite_bucket_shards write` appends.
`request-captions` writes the media and a batch file that asks for a description, a caption and altered captions of each row.
`request-checks` writes the batch of a second call, which judges candidate wrong captions, and `write-back` turns its answers into columns.
`write-captions` makes them from the first call alone.
Only sets that the tool names are sent to an outside service, and a batch that could cost more than `--dollars-left` is refused.

`mine_core_rows` lists the pictures that public models place differently and that hold the most to see.
`sample` draws the rows, `select` scores them and refuses those near a test, repeated, too small or misshapen, and `show` writes a page of them.

`annotate_spatial_captions` derives columns of training shards from outside labels, as lists that `rewrite_bucket_shards write` appends.
Its verb `spatial-captions` gives each clip of Charades up to four sentences of where Action Genome's labels put two objects around the person, each with a twin that exchanges their places.
It reads the labels only if their SHA-256 is that of the file it was checked on, and refuses a pickle that names a global, builds an object or calls anything before it is decoded.

```sh
cargo run --release --bin annotate_spatial_captions -- spatial-captions --labels labels.pkl --input corpus --output spatial.parquet charades/v4/train
```

## Packing Shards

`pack_downloads_into_shards` turns downloads into training shards, one verb for each kind of download:

- `pack_downloads_into_shards pictures <sets>` packs the pictures of a set into `.tar` files with a row for each picture beside them.
- `pack_downloads_into_shards clips plan|write <dataset>` cuts the films of a dataset into keyframe-aligned clips.
- `pack_downloads_into_shards merge <prefix>` rewrites the small shards of one subset into few.
- `pack_downloads_into_shards extents <prefix>` lists the stored extent of clips and recordings.
- `pack_downloads_into_shards pairs <sets>` shapes downloaded text pairs into sets.
- `pack_downloads_into_shards wikipedia hold-out|export` makes retrieval pairs from the articles of USearchWiki.

Each file in `scripts/datasets/` says what a dataset's download holds and how it is read, and `scripts/library/downloads_and_row_readers.rs` declares the four kinds of reader: pictures, films, pairs, and shards of a shape of their own.
Each verb runs on one ForkUnion pool whose workers keep what they read, made and counted, and the verb adds those up once the pool is done.
`pack_downloads_into_shards clips` takes `--threads`, by default every core the process may run on, `pack_downloads_into_shards wikipedia export` takes it with 256 by default, and the other verbs use every core.

| Before                         | After                                                |
| ------------------------------ | ---------------------------------------------------- |
| `pair-sets stackexchange ...`  | `pack_downloads_into_shards pairs stackexchange ...` |
| `wikipedia-pairs hold-out ...` | `pack_downloads_into_shards wikipedia hold-out ...`  |
| `wikipedia-pairs export ...`   | `pack_downloads_into_shards wikipedia export ...`    |

__Pictures.__
`pack_downloads_into_shards pictures` packs three downloaded sets, `seraphim-drones`, `fireviewer` and `datacomp-small`.
A JPEG of one sequential scan within the set's pixels is stored in the bytes it arrived in, and any other within them in the same coefficients as one sequential scan.
A larger one is shrunk to the set's pixels and encoded once, and one in a layout the loader does not decode on the GPU is encoded at its own size.
A picture that does not decode, or is no JPEG, is counted and left out.
A set fetched by address gets each picture's `address` and its source's text as `original_caption_english`, and a picture whose shape is no longer the one its source names is counted and left out.
`collection` names the gathered set that a picture is from, where the source says.
`other_class_grounding` names only classes that the same collection marks, since a class that it never marks may be in the picture.
The source's own test split goes to `test/`, and a file that the source holds twice is kept once.
It names each picture's `item` and `source` from the file as the source holds it, and writes no caption of its own.

__Clips.__
`pack_downloads_into_shards clips` stream-copies each clip, or first transcodes it to 8-bit 4:2:0 H.264 with libx264, in the range it had, when the codec is outside `video_codec_t` or its pixels are other than the 8-bit 4:2:0 that NVDEC decodes.
It writes each clip's `key`, `item` and `source` itself, from the SHA-256 of the clip and of its film.
Clips some caption overlaps go to the set's captioned shards, `captioned-*` unless the set names others, and the rest to `uncaptioned-*`, with labels in a `grounding` column.
The official test videos of Nexar and XD-Violence are packed apart, as the sets `nexar-heldout` and `xd-violence-heldout`.
A film listed in `--withhold` is packed into `test/excluded-overlap-*` shards instead of train.
`plan` reads and probes every film and says what `write` would do; `write` journals each film in `<state>/<dataset>.tsv` once the shards holding its clips are complete.
With `--bucket`, each complete shard is put into the bucket as a new object and leaves the local folder.
Films of one size go to one worker in the order listed, so the first of two films with the same bytes is the one packed.
Each worker numbers its shards of a subset from its own place after those held, every `--threads`-th number, so a pass may leave gaps.
Each worker completes a subset's shard only when it is full or the pass ends, and `pack_downloads_into_shards merge <prefix>` rewrites the small shards of one subset into as few shards of up to 1 GiB as their bytes allow, deleting the old ones only after the new ones are read back.

__Extents.__
A clip that `clips` cuts has `stored_width`, `stored_height`, `stored_frames` and `stored_seconds` in its row, with `film_has_sound`, which says whether its film had a sound track before the clip was cut without it.
`pack_downloads_into_shards extents <prefix>` lists the first four of every clip or recording under a prefix, for `rewrite_bucket_shards write --new-columns`.
Frames are the packets of the first video stream, counted, and a recording has only its seconds.

__Pairs.__
`pack_downloads_into_shards pairs` makes sixteen sets: `stackexchange`, `stackoverflow`, `hackernews`, `s2orc`, `c4-200m`, `google-text-norm`, `github-typo`, `msmarco`, `webfaq`, `webfaq-aligned`, `webfaq-negatives`, `cc-news`, `arxiv-abstracts`, `fineweb`, `fineweb-2` and `pes2o`.
The three WebFAQ sets are made from its earlier releases, `webfaq/v1` and `webfaq/v2` under `--sources`.
`cc-news` draws up to 200,000 titles with their articles in each language, and `arxiv-abstracts` takes every title with its abstract.
`fineweb`, `fineweb-2` and `pes2o` hold documents alone, and a draw of `fineweb-2` is made in each language.
A set of pairs is a random draw of two million, or of `--limit`.
Each worker keeps its own first pairs by rank, up to about twice the limit, and the draw keeps the first of them all, so a draw holds up to twice the limit for every worker.
`--parts` draws every pair, reading the source that many times and keeping another part of the pairs each time.
`msmarco`, `stackoverflow` and the WebFAQ sets are always written whole.
`stackexchange` reads every site but Stack Overflow, which `stackoverflow` reads from the full archive.
`stackoverflow` pairs a question with its accepted answer, and streams them out of Stack Exchange's archive with `7zz`, which must be on the path.
An answer that readers voted below zero is left out, even if the asker accepted it.
Until they are paired, its questions and answers spill into a folder under `--scratch`, which is removed at the end.
Its text keeps the words of lists, links and emphasis, and marks code as Markdown does.
It does not remove rows that match a test, so `check_shards_against_tests text` comes after it.

__Wikipedia.__
`pack_downloads_into_shards wikipedia export` writes three sets from the articles of USearchWiki: a section's title with its text, the words of links with the lead they reach, and a subject's title with its lead in many languages.
`pack_downloads_into_shards wikipedia hold-out` lists the articles that never train, and `export` leaves them out.

## Text

The text stack spans masked-language pretraining (`MLM`), contrastive retrieval `pairs`, and hard-negative `triplets`, across 40+ natural languages and several programming languages.

### Web & Reference

Web crawls, encyclopedias and papers carry most of the masked-language pretraining.

| Dataset                       | Role       | Format  | Epochs |
| ----------------------------- | ---------- | ------- | -----: |
| ✔ [FineWeb][fineweb]          | MLM        | parquet |      — |
| ✔ [FineWeb-2][fineweb2]       | MLM        | parquet |      — |
| ✔ [FineWiki][finewiki]        | MLM, pairs | parquet |      — |
| ✔ [peS2o][pes2o]              | MLM        | parquet |      — |
| ✔ [S2ORC][s2orc]              | MLM, pairs | parquet |      3 |
| ✔ [arXiv][arxiv]              | pairs      | parquet |      — |
| ✔ [arXiv Abstracts][arxivabs] | pairs      | parquet |      3 |
| ✔ [CC-News][ccnews]           | MLM, pairs | parquet |      3 |
| 🔜 [FineWeb-Edu][fineweb-edu] | MLM        | parquet |      — |
| 🔜 [RedPajama-V2][redpajama]  | MLM        | parquet |      — |

- FineWeb: English web, 10 million documents drawn from the 10BT sample
- FineWeb-2: Multilingual web, 42 languages
- FineWiki: Wikipedia, 325 languages ¹
- peS2o: AI2 scientific full text
- S2ORC: Abstracts; abstract → citation pairs
- arXiv: Article → abstract
- arXiv Abstracts: 2M papers up to 2021; title → abstract
- CC-News: 8.8M news articles in 85 languages, title → article; no license stated
- FineWeb-Edu: Quality-filtered web ²
- RedPajama-V2: Alternative crawl ²

> ¹ FineWiki globs every `<lang>wiki/` subdirectory — 325 languages including 3-letter codes.
> ² FineWeb-Edu (quality-filtered) and RedPajama-V2 (different crawl and filtering) are wishlist diversifiers that add bias variety without re-downloading the same FineWeb pages.

[fineweb]: https://huggingface.co/datasets/HuggingFaceFW/fineweb
[fineweb2]: https://huggingface.co/datasets/HuggingFaceFW/fineweb-2
[finewiki]: https://huggingface.co/datasets/wikimedia/wikipedia
[pes2o]: https://huggingface.co/datasets/allenai/peS2o
[s2orc]: https://github.com/allenai/s2orc
[arxiv]: https://huggingface.co/datasets/ccdv/arxiv-summarization
[arxivabs]: https://huggingface.co/datasets/gfissore/arxiv-abstracts-2021
[ccnews]: https://huggingface.co/datasets/CloverSearch/cc-news-mutlilingual
[fineweb-edu]: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
[redpajama]: https://huggingface.co/datasets/togethercomputer/RedPajama-Data-V2

### Retrieval Pairs

Query and passage pairs train the contrastive retrieval objectives, some with mined hard negatives.

| Dataset                          | Role            | Format         | Epochs |
| -------------------------------- | --------------- | -------------- | -----: |
| ✔ [MS MARCO][msmarco]            | pairs, triplets | parquet        |      3 |
| 🔜 [mMARCO][mmarco]              | pairs           | parquet        |      1 |
| ✔ [Mr. TyDi][mrtydi]             | triplets        | parquet        |      3 |
| ✔ [Natural Questions][nq]        | pairs           | parquet        |      3 |
| ✔ [HotpotQA][hotpotqa]           | pairs           | parquet        |      3 |
| ✔ [ELI5][eli5]                   | pairs           | parquet        |      — |
| ✔ [GooAQ][gooaq]                 | pairs           | parquet        |      1 |
| ✔ [PAQ][paq]                     | pairs           | parquet        |      1 |
| ✔ [AllNLI][allnli]               | triplets        | parquet        |      3 |
| ✔ [Quora][quora]                 | triplets        | parquet        |      3 |
| ✔ [WikiAnswers][wikianswers]     | pairs           | parquet        |      3 |
| ✔ [StackExchange][stackexchange] | MLM, pairs      | parquet        |      3 |
| ✔ [HackerNews][hackernews]       | MLM, pairs      | parquet        |      3 |
| ✔ [WebInstruct][webinstruct]     | pairs           | parquet        |      — |
| ✔ [OpenHermes 2.5][openhermes]   | pairs           | JSON → parquet |      — |
| 🔜 [Infinity-Instruct][infinity] | pairs           | parquet        |      — |

- MS MARCO: query → passage; 1 or 50 BM25 hard negatives ¹
- mMARCO: multilingual MS MARCO ²
- Mr. TyDi: 11-language retrieval, multiple positives per query
- Natural Questions: query → answer
- HotpotQA: multi-hop question → passage
- ELI5: question → long-form answer
- GooAQ: question → answer
- PAQ: 64M synthetic QA pairs
- AllNLI: NLI anchor / positive / negative
- Quora: duplicate-question pairs
- WikiAnswers: 27M paraphrase pairs
- StackExchange: title → answer; duplicate pairs ³
- HackerNews: title → body
- WebInstruct: 481K instruction Q → A ⁴
- OpenHermes 2.5: 1M conversational instructions ⁴
- Infinity-Instruct: 7M+ instructions ⁵

> ¹ Named `msmarco` (pairs), `msmarco_triplet` (one BM25 hard negative), and `msmarco_triplet50` (fifty negatives reshaped on device via `cudf.melt`).
> ² Multilingual MS MARCO, staged but still awaiting a mixture entry and downloader.
> ³ Title → top-answer pairs feed contrastive training while the long-form body feeds MLM via `stackexchange_text`, with duplicate-question pairs as a separate config.
> ⁴ WebInstruct routes through the standard pair loader; OpenHermes is flattened to a flat (prompt, response) parquet by the `text_jsonl` source kind and then read through the same loader.
> ⁵ The largest open instruction corpus, on the wishlist and not yet staged.

[msmarco]: https://microsoft.github.io/msmarco/
[mmarco]: https://huggingface.co/datasets/unicamp-dl/mmarco
[mrtydi]: https://huggingface.co/datasets/castorini/mr-tydi
[nq]: https://ai.google.com/research/NaturalQuestions
[hotpotqa]: https://hotpotqa.github.io/
[eli5]: https://huggingface.co/datasets/sentence-transformers/eli5
[gooaq]: https://huggingface.co/datasets/sentence-transformers/gooaq
[paq]: https://github.com/facebookresearch/PAQ
[allnli]: https://huggingface.co/datasets/sentence-transformers/all-nli
[quora]: https://huggingface.co/datasets/sentence-transformers/quora-duplicates
[wikianswers]: https://huggingface.co/datasets/sentence-transformers/wikianswers-duplicates
[stackexchange]: https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_title_body_jsonl
[hackernews]: https://huggingface.co/datasets/OpenPipe/hacker-news
[webinstruct]: https://huggingface.co/datasets/TIGER-Lab/WebInstructSub
[openhermes]: https://huggingface.co/datasets/teknium/OpenHermes-2.5
[infinity]: https://huggingface.co/datasets/BAAI/Infinity-Instruct

### Choices

Questions with lettered options train the choice head through `text_choices.json`.
That mixture also asks questions made from seven pair sets: MS MARCO, mMARCO, MIRACL, Mr. TyDi, WebFAQ's negatives, AllNLI and Quora.

| Dataset                             | Role              | Format         | Epochs |
| ----------------------------------- | ----------------- | -------------- | -----: |
| ✔ [SearchDecision-Bench][searchjev] | choices           | JSON → parquet |      — |
| ✔ [XNLI][xnli]                      | choices, triplets | parquet        |      3 |
| ✔ [PIQA][piqa]                      | choices, triplets | parquet        |      3 |
| ✔ [ARC][arc]                        | choices           | parquet        |      — |
| ✔ [CommonsenseQA][commonsenseqa]    | choices           | parquet        |      — |

- SearchDecision-Bench: 407K choices and true-or-false questions, with a probability for every option
- XNLI: 128K premises, each in 15 languages, with sentences that follow from it, contradict it or do neither ¹ ²
- PIQA: 16K everyday goals, each with a solution that works and one that does not ²
- ARC: 3.4K grade-school science questions with three to five answers
- CommonsenseQA: 9.7K questions about everyday concepts with five answers

> ¹ The pairs leave out the English subset, as AllNLI holds the same sentences.
> ² The source of XNLI states no license, and that of PIQA gives it as unknown.

`download_searchjev_decisions.py` makes the first set and `download_choice_sets.py` the others.
`choice_columns.py` makes the questions of the pair sets, as columns for `rewrite_bucket_shards write --new-columns`.

[searchjev]: https://huggingface.co/datasets/SearchJev/search_jev_unified_v2_release_20260928
[xnli]: https://huggingface.co/datasets/facebook/xnli
[piqa]: https://huggingface.co/datasets/ybisk/piqa
[arc]: https://huggingface.co/datasets/allenai/ai2_arc
[commonsenseqa]: https://huggingface.co/datasets/tau/commonsense_qa

### Personal Search

The on-device local fuzzy-search use case — a short, typo-laden query against a user's own email / messages / notes — has no single public corpus, so the mixture pairs the few public email + chat sets with synthetic surface robustness from the augmentation family (date / number / casing / spelling variants; see `### Denoising & Normalization`).
Each entry slots into the mixture JSONs' `(positive_anchor / positive_target / negative_target)` field contract; hard negatives are BM25- or ANN-mined at pack time where the source ships none.
The augmentation family supplies the _multi-positive_ side by construction: each query variant (reformatted date, regrouped digits, mixed case, injected typo) is an additional positive of the same target, which is also what satisfies the multi-positive/multi-negative CSR guard.

| Dataset                      | Role  | Format         | Epochs |
| ---------------------------- | ----- | -------------- | -----: |
| ✔ [Enron Email][enron]       | pairs | tar → parquet  |      — |
| ✔ [AESLC][aeslc]             | pairs | parquet        |      — |
| 🔜 [Ubuntu Dialogue][ubuntu] | pairs | parquet        |      — |
| 🔜 [Taskmaster][taskmaster]  | pairs | JSON → parquet |      — |
| 🔜 [MultiWOZ][multiwoz]      | pairs | JSON → parquet |      — |
| 🔜 [WikiHow][wikihow]        | pairs | parquet        |      — |

- Enron Email: subject → body, the only large real email corpus ¹
- AESLC: email body → subject line (Annotated Enron Subject Line) ²
- Ubuntu Dialogue: multi-turn chat context → next turn, informal register
- Taskmaster: task-oriented dialog turn → response across 6 domains
- MultiWOZ: multi-domain goal-oriented dialog turn → response
- WikiHow: step title → step body, a public proxy for note-like short docs ³

> ¹ Public (FERC release); named `enron_email` and acquired via `uv run scripts/datasets/download_enron.py`.
> Thread → reply pairs and cross-thread hard-negative mining remain future work.
> ² Named `aeslc` and fetched by `fetch_downloads_by_ranges source aeslc`.
> ³ Notes are private by nature, so no public corpus exists.

For Enron, the `webdataset` source kind muxes the tarball into `(subject, body)` pairs (quoted / forwarded thread history stripped).
AESLC has ~14K body → subject pairs where the subject is a terse, abbreviation-heavy "query" over the body, matching the short-query regime.
For notes, WikiHow's title → body and the synthetic augmentation variants stand in until any opt-in on-device personalization is added.

[enron]: https://www.cs.cmu.edu/~enron/
[aeslc]: https://huggingface.co/datasets/aeslc
[ubuntu]: https://huggingface.co/datasets/sentence-transformers/ubuntu-dialogue
[taskmaster]: https://github.com/google-research-datasets/Taskmaster
[multiwoz]: https://huggingface.co/datasets/multi_woz_v22
[wikihow]: https://huggingface.co/datasets/wikihow

### Code

Code corpora pair docstrings with functions and group equivalent solutions.

| Dataset                              | Role         | Format                | Epochs |
| ------------------------------------ | ------------ | --------------------- | -----: |
| ✔ [CodeSearchNet][codesearchnet]     | MLM, pairs   | parquet               |      — |
| ✔ [POJ-104][poj104]                  | pairs        | parquet               |      — |
| ✔ [The Vault][thevault]              | pairs        | parquet               |      1 |
| ✔ [XLCoST][xlcost]                   | pairs        | parquet               |      3 |
| ✔ [CommitPackFT][commitpackft]       | pairs        | parquet               |      — |
| ✔ [CodeContests][codecontests]       | triplets     | parquet               |      — |
| ✔ [ComPile-IR][compile-ir]           | MLM          | parquet               |      — |
| ✔ [The Stack v2][thestack]           | MLM, pairs   | parquet               |      — |
| ✔ [CommitPackFT-apply][commitpackft] | denoise pair | parquet               |      — |
| 🔜 [the-Stack lint/format][thestack] | denoise pair | parquet (+ generated) |      — |
| 🔜 [CodeNet][codenet]                | pairs        | tar → parquet         |      — |
| 🔜 [AnghaBench / ExeBench][exebench] | pairs        | parquet               |      — |

- CodeSearchNet: docstring → function, 6 languages
- POJ-104: 104 C++ problems × ~500 clone solutions; equivalence-class positives
- The Vault: docstring → function, 10 languages, 11 docstring styles
- XLCoST: NL → code aligned across 7 languages
- CommitPackFT: commit message → diff, 277 languages
- CodeContests: problem → solution; wrong solutions as hard negatives ¹
- ComPile-IR: LLVM IR modules ²
- The Stack v2: \~1T tokens, 86 languages ³
- CommitPackFT-apply: `[old + subject] → new` fast-apply ⁴
- the-Stack lint/format: deterministic ruff/black/gofmt before → after ³
- CodeNet: 14M submissions, 50+ languages ⁵
- AnghaBench / ExeBench: C → LLVM IR pairs ⁶

> ¹ Fetched by `fetch_downloads_by_ranges source code-contests`.
> ² Production LLVM IR from Rust / Julia / Swift / C-C++ (\~1.3T tokens).
> ³ Named `starcoderdata` (single-text code-MLM, full files beyond CommitPackFT's diffs).
> ⁴ A sibling view of `commitpackft` — `old_contents` + the commit `subject` → `new_contents`.
> ⁵ Wishlist competitive submissions carrying accept/reject, CPU-time, and memory labels with the broadest language coverage of the code sets.
> ⁶ Wishlist whose source ↔ IR pairs need a clang `-emit-llvm` pass, with ExeBench also shipping I/O examples for execution-grounded objectives.

StarCoderData is fetched by `fetch_downloads_by_ranges source starcoderdata` (86 languages, gated, so it needs `HF_TOKEN`); the same corpus also feeds the deterministic lint/format before → after pairs, which are still 🔜.
The view serves non-AR copy/edit fast-apply, expressed as the separate `commitpackft_apply` mixture entry reusing `paired_loader_parquet_t`.
The HF mirrors leave their parquet schema undocumented.

CodeContests has a competition-skewed language mix (C++ / Python / Java) that buys NL ↔ code alignment and equivalence supervision rather than language breadth.
ComPile-IR is staged as a capped file count via `fetch_downloads_by_ranges source compile-ir --files N` so the mixture weight, not the byte count, controls representation.

[codesearchnet]: https://github.com/github/CodeSearchNet
[poj104]: https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/Clone-detection-POJ-104
[thevault]: https://huggingface.co/datasets/Fsoft-AIC/the-vault-function
[xlcost]: https://huggingface.co/datasets/codeparrot/xlcost-text-to-code
[commitpackft]: https://huggingface.co/datasets/bigcode/commitpackft
[codecontests]: https://huggingface.co/datasets/deepmind/code_contests
[compile-ir]: https://huggingface.co/datasets/llvm-ml/ComPile
[thestack]: https://huggingface.co/datasets/bigcode/the-stack-v2
[codenet]: https://github.com/IBM/Project_CodeNet
[exebench]: https://huggingface.co/datasets/jordiae/exebench

### Denoising & Normalization

Paired `(corrupted → canonical)` transductions that pressure the uniform byte encoder toward surface-invariant semantics (the denoising-autoencoder regularizer in `NORMALIZATION_TASKS.md`).
These now parse through the mixture JSONs' `(positive_anchor, positive_target)` contract on the standard `paired_loader_parquet_t` path, supplying the multi-positive surface-robustness side of the personal-search mixture; in-place corruption-MLM over the web corpora above remains a complementary cheap vehicle.

| Dataset                                 | Role             | Format         | Epochs |
| --------------------------------------- | ---------------- | -------------- | -----: |
| ✔ [C4\_200M][c4200m]                    | denoise pair     | zip → parquet  |      1 |
| ✔ [Google Text Normalization][googletn] | denoise pair     | CSV → parquet  |      1 |
| 🔜 [LogHub / LogHub-2.0][loghub]        | denoise, extract | logs → parquet |      — |
| ✔ [PleIAs Post-OCR][pleias]             | denoise pair     | parquet        |      — |
| ✔ [GitHub Typo Corpus][githubtypo]      | denoise pair     | parquet        |      3 |

- C4\_200M: 185M synthetic GEC pairs; permissive training bulk ¹
- Google Text Normalization: written ↔ spoken hard classes; best non-AR fit ²
- LogHub / LogHub-2.0: `{time}{source}{priority}{message}` schema-fill
- PleIAs Post-OCR: \~1B words permissive OCR → clean
- GitHub Typo Corpus: real code-comment-register typos ³

> ¹ Named `c4_200m`, fetched by `fetch_downloads_by_ranges source c4-200m` and packed by `pack_downloads_into_shards pairs c4-200m`.
> The gold GEC sets (cLang-8, JFLEG, W\&I+LOCNESS, CoNLL-2014) stay as evals because they are non-commercial or gated.
> ² Named `google_text_norm`, fetched by `fetch_downloads_by_ranges source google-text-norm` and packed by `pack_downloads_into_shards pairs google-text-norm`.
> Ships via the `pavanBuduguppa/asr_inverse_text_normalization` mirror of the Sproat data (the original GCS bucket is now gated).
> ³ Named `github_typo`, fetched by `fetch_downloads_by_ranges source github-typo` and packed by `pack_downloads_into_shards pairs github-typo`.

The corpus comes from the `chirunder/github_typo_corrections` parquet mirror (the upstream S3 bucket is decommissioned); ~353K real edits with the best register match to the code mix, but a murky GitHub-ToS license — stage research-only, complementing the free synthetic keyboard/OCR-confusion generators.

C4_200M is C4-derived with Apache-licensed corruption code — the permissive workhorse for the semantic-regularizer A/B.
For Google Text Normalization, a sentence that reads aloud as it is written is refused like any text paired with itself, so only sentences with class-conditional rewrites (date / cardinal / ordinal / decimal / money / measure / time / telephone / electronic / fraction / address / letters) reach the loss — the sweet spot for the one-pass non-AR head.

[c4200m]: https://huggingface.co/datasets/liweili/c4_200m
[googletn]: https://github.com/rwsproat/text-normalization-data
[loghub]: https://github.com/logpai/loghub
[pleias]: https://huggingface.co/datasets/PleIAs/Post-OCR-Correction
[githubtypo]: https://github.com/mhagiwara/github-typo-corpus

### Safety & Robustness

A defensive content-moderation / safe-search track, mirroring the de-identification track: the model learns a robust toxic/benign boundary, never a generation target.
CSAM is entirely out of scope.

| Dataset                      | Role   | Format        | Epochs |
| ---------------------------- | ------ | ------------- | -----: |
| ✔ [ToxiGen][toxigen]         | safety | parquet       |      — |
| ✔ [Civil Comments][civilcom] | safety | parquet       |      — |
| 🔜 [Hateful Memes][hmemes]   | safety | —             |      — |
| ✔ [XD-Violence][xdv]         | safety | mp4 → parquet |      — |
| ✔ [UCF-Crime][ucfc]          | safety | zip → parquet |      3 |

- ToxiGen: ~260K implicit toxic/benign statements over 13 groups; text+label ¹
- Civil Comments: ~1.9M real comments with continuous toxicity scores; text+label, CC0 ²
- Hateful Memes: multimodal hate; Meta/DrivenData-gated, non-commercial — not HF-stageable ³
- XD-Violence: weakly-labeled violence, listed under Video ⁴
- UCF-Crime: 13 real-crime surveillance classes, listed under Video ⁵

> ¹ `toxigen`, acquired via `uv run scripts/datasets/download_toxigen.py` (the `hf_snapshot` source kind; configs annotated+train → flat text/label/toxicity_score/target_group/corpus).
> RESEARCH-USE: no SPDX license on HF — vet before commercial.
> `label==1/0` is the unsafe/safe contrastive split.
> ² `civil_comments`, acquired via `uv run scripts/datasets/download_civil_comments.py` (the `hf_snapshot` source kind; same flat schema; label from toxicity ≥ 0.5).
> ³ Original gated via DrivenData under a Meta research-only / non-commercial agreement; HF mirrors are unlicensed re-uploads — not staged.
> ⁴ `jherng/xd-violence` (MIT tag) ships the raw MP4 clips beside C3D/I3D/Swin `.npy` features.

`fetch_downloads_by_ranges source xd-violence` pulls only the videos, and `pack_downloads_into_shards clips` cuts them like the other Video sets.
> ⁵ `jinmang2/ucf_crime` (cc0 tag) ships anomaly/normal video zips; `uv run scripts/datasets/download_ucf_crime.py` joins them to the UCA sentences, and the license provenance still needs vetting.

Civil Comments is CC0-1.0, commercial-OK.

[toxigen]: https://huggingface.co/datasets/toxigen/toxigen-data
[civilcom]: https://huggingface.co/datasets/google/civil_comments
[hmemes]: https://hatefulmemeschallenge.com/
[xdv]: https://huggingface.co/datasets/jherng/xd-violence
[ucfc]: https://huggingface.co/datasets/jinmang2/ucf_crime

## Images

The image stack spans captioned pairs for contrastive training, grounding, instructions, documents, privacy and dense labels.

### Captioning & Contrastive

Captioned images train the image-text contrastive objective.

| Dataset                         | Role       | Format               | Epochs |
| ------------------------------- | ---------- | -------------------- | -----: |
| ✔ [COCO Captions][coco]         | image-text | parquet              |      3 |
| ✔ [Conceptual 12M][cc12m]       | image-text | WebDataset → parquet |      1 |
| ✔ [LAION-CC3M][cc3m]            | image-text | WebDataset → parquet |      1 |
| ✔ [DataComp-small][datacomp]    | image-text | addresses → parquet  |      1 |
| 🔜 [BLIP3-KALE][kale]           | image-text | parquet (URLs)       |      — |
| 🔜 [LAION-Aesthetics][laionaes] | image-text | parquet (URLs)       |      — |
| 🔜 [ImageNet][imagenet]         | image      | JPEG                 |      — |
| ✔ [DOCCI][docci]                | image-text | parquet              |      — |
| ✔ [XM3600][xm3600]              | image-text | parquet              |      — |
| ✔ [RSICD][rsicd]                | image-text | parquet              |      3 |
| ✔ [DocLayNet][doclaynet]        | image-text | parquet              |      1 |

- COCO Captions: human captions; 5 per image ¹
- Conceptual 12M: 12M web alt-text pairs ²
- LAION-CC3M: \~3M web image-text pairs ²
- DataComp-small: 12.8M CLIP-scored pairs ³
- BLIP3-KALE: 171M synthetic captions ³
- LAION-Aesthetics: aesthetic-filtered web ³
- ImageNet: pre-resized; linear-probe evaluation only
- DOCCI: \~15K images, one long dense human description each ⁴
- XM3600: 3,600 geo-diverse images, HUMAN captions in 36 languages ⁴
- RSICD: \~11K remote-sensing / aerial images, 5 captions each ⁴
- DocLayNet: document pages; weak captions = layout class names ⁴

> ¹ The first non-empty caption is the positive.
> ² Repacked from WebDataset tars to parquet by the `webdataset` source kind and read zero-copy through `paired_loader_parquet_t`.
> ³ URL-only metadata (CLIP scores but no decoded bytes), so each is fetched by `fetch_downloads_by_ranges source <name>` before a loader can read it.
> ⁴ Single-file pull + repack (image struct + a `captions` list<string>).

All ship decoded bytes (no URL fetch): DOCCI's dense human description, XM3600's 36-language human captions (cross-lingual multi-positive), RSICD's 5 captions, and DocLayNet's layout class names (a WEAK signal — its bbox/mask head is out of scope).

[coco]: https://cocodataset.org
[cc12m]: https://github.com/google-research-datasets/conceptual-12m
[cc3m]: https://github.com/google-research-datasets/conceptual-captions
[datacomp]: https://huggingface.co/datasets/mlfoundations/datacomp_small
[kale]: https://huggingface.co/datasets/Salesforce/blip3-kale
[laionaes]: https://laion.ai/blog/laion-aesthetics/
[imagenet]: https://www.image-net.org/
[docci]: https://huggingface.co/datasets/ljnlonoljpiljm/docci
[xm3600]: https://huggingface.co/datasets/floschne/xm3600
[rsicd]: https://huggingface.co/datasets/arampacha/rsicd
[doclaynet]: https://huggingface.co/datasets/ds4sd/DocLayNet-v1.1

### Grounding

Grounding corpora tie phrases and modifiers to regions or target images.

| Dataset                         | Role        | Format             | Epochs |
| ------------------------------- | ----------- | ------------------ | -----: |
| ✔ [Visual Genome][visualgenome] | image-text  | parquet            |      1 |
| ✔ [Flickr30k][flickr30k]        | image-text  | parquet            |      — |
| ✔ [Fashion-IQ][fashioniq]       | image-text  | parquet            |      1 |
| 🔜 [FineHARD][finehard]         | region-text | URL/JSON → parquet |      — |
| 🔜 [STRAP][strap]               | region-text | annotation parquet |      — |

- Visual Genome: \~108K images, dense region descriptions (≤16 per image, multi-positive) ²
- Flickr30k: caption retrieval; Entities variant is phrase → bbox, gated ¹
- Fashion-IQ: composed retrieval; SIMPLIFIED to (modifier caption, target image) ³
- FineHARD: 12M images, 40M described boxes, 10M hard negatives; Apache-2.0 tag, source-image rights separate; images fetched with img2dataset
- STRAP: 2M images, 10.35M objects; no image bytes; CC BY 4.0 tag conflicts with research-only / no-redistribution access terms

> ¹ The plain `nlphuji/flickr30k` captions mirror is parquet; the Flickr30k-Entities grounding variant (276K phrase → bbox links) is a separate, gated artifact.
> ² Acquired via `uv run scripts/datasets/download_visual_genome.py` (the `hf_snapshot` source kind, nirmalendu01/visual_genome mirror, image bytes inline).
> ³ Fashion-IQ is natively a (reference image, modifier text, target image) triplet.
> Proper composed retrieval needs a bespoke triplet loader.

The pull flattens up to 16 region descriptions per image into a `captions` list<string>; the bbox/relation graph stays out of scope.
The `royokong/fashioniq_val` mirror ships both images' bytes, but it is staged here as a lossy (modifier, target) pair (reference dropped, val-only ~6K).

[fashioniq]: https://huggingface.co/datasets/royokong/fashioniq_val

[visualgenome]: https://homes.cs.washington.edu/~ranjay/visualgenome/
[flickr30k]: https://huggingface.co/datasets/nlphuji/flickr30k
[finehard]: https://huggingface.co/datasets/qihoo360/FineHARD
[strap]: https://huggingface.co/datasets/vrg-prague/STRAP

### Label Sets

Sets packed by `pack_downloads_into_shards pictures`, whose pictures carry the classes their source marks and no caption.
Neither is named by a mixture yet.

| Set                 | Shows                        | Training rows | Test rows | Withheld | Licence                      |
| ------------------- | ---------------------------- | ------------: | --------: | -------: | ---------------------------- |
| `seraphim-drones` ¹ | drones, and pictures without |        73,712 |     8,349 |    1,422 | CC BY 4.0                    |
| `fireviewer` ²      | fire and smoke from above    |         8,779 |     8,584 |   24,751 | CC BY-SA 4.0 or Apache 2.0 ³ |

> ¹ Withheld are 18 rows a frozen test holds, 1,213 that `military-objects` holds, and 191 that its own test part holds.
> ² From lookouts, drones and satellites; withheld are 527 rows that `wildfire-smoke` holds, and all but one picture of each camera view and label set.
> ³ By row.

### VLM Instructions

Instruction corpora are staged for later vision-language tiers.

- 🔜 [LLaVA (Mix-665K)][llava]: image-text; JSON → parquet; single-image instruction SFT, Apache-2.0; epochs —
- 🔜 [ShareGPT4V][sharegpt4v]: image-text; JSON → parquet; dense GPT-4V captions, CC BY 4.0; epochs —
- 🔜 [M4-Instruct][m4]: image-text; ZIP → parquet; multi-image instruction tuning ¹; epochs —

> ¹ Per-task ZIP archives with varied schemas; needs a repack to parquet plus an instruction loader before training can read it.

[llava]: https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K
[sharegpt4v]: https://huggingface.co/datasets/Lin-Chen/ShareGPT4V
[m4]: https://huggingface.co/datasets/lmms-lab/M4-Instruct-Data

### Documents

Scanned documents with words and boxes are staged for document understanding.

- 🔜 [FUNSD][funsd]: document; parquet; Scanned forms; words + boxes + NER ¹; epochs —
- 🔜 [FUNSD-LayoutLMv3][funsd-v3]: document; parquet; LayoutLMv3 repackaging of FUNSD ¹; epochs —

> ¹ Form-understanding corpora (149 train + 50 test) whose image struct loads today but whose word / bbox / NER layout needs a layout-aware loader.

Form-understanding corpora can double as an OCR-region → normalization probe.

[funsd]: https://guillaumejaume.github.io/FUNSD/
[funsd-v3]: https://huggingface.co/datasets/nielsr/funsd-layoutlmv3

### Privacy & De-identification

Faces, persons and license plates with boxes train the redaction tasks.

| Dataset                     | Role   | Format               | Epochs |
| --------------------------- | ------ | -------------------- | -----: |
| 🔜 [WIDER FACE][widerface]  | redact | imgs+boxes → parquet |      — |
| 🔜 [CrowdHuman][crowdhuman] | redact | imgs+boxes → parquet |      — |
| 🔜 [CCPD][ccpd]             | redact | imgs+quads → parquet |      — |
| 🔜 [RodoSol-ALPR][rodosol]  | redact | imgs+quads → parquet |      — |
| 🔜 _synthetic composites_   | redact | rendered → parquet   |      — |

- WIDER FACE: face detection, 32K images / 393K faces; heavy scale, pose, occlusion variation
- CrowdHuman: dense persons in crowds; head, visible, and full-body boxes
- CCPD: \~250K license plates with 4-corner polygons and plate strings (China)
- RodoSol-ALPR: Brazilian car + motorcycle plates; geographic coverage beyond CCPD
- synthetic composites: faces / plates / PII composited onto scenes → unlimited exact masks, no labeling

> The training target is a per-pixel __redaction mask__ keyed by type (face / plate / person / PII), composited (blur / replace) _externally_ so the encoder never regenerates pixels.

The street corpora below (Cityscapes, Mapillary) and the on-disk DROID dashcam clips supply in-the-wild faces + plates; synthetic compositing is the scalable, annotation-free source.

[widerface]: http://shuoyang1213.me/WIDERFACE/
[crowdhuman]: https://www.crowdhuman.org/
[ccpd]: https://github.com/detectRecog/CCPD
[rodosol]: https://github.com/raysonlaroca/rodosol-alpr-dataset

### Dense Labeling

Per-pixel labels train segmentation, and some double as redaction data.

| Dataset                          | Role        | Format               | Epochs |
| -------------------------------- | ----------- | -------------------- | -----: |
| 🔜 [ADE20K][ade20k]              | seg         | imgs+masks → parquet |      — |
| 🔜 [COCO-Stuff][cocostuff]       | seg         | imgs+masks → parquet |      — |
| 🔜 [Cityscapes][cityscapes]      | seg, redact | imgs+masks → parquet |      — |
| 🔜 [Mapillary Vistas][mapillary] | seg, redact | imgs+masks → parquet |      — |
| 🔜 [SA-1B][sa1b]                 | masks       | imgs+masks → parquet |      — |

- ADE20K: scene parsing, 150 classes; the semantic-segmentation standard
- COCO-Stuff: things + stuff, 171 classes, \~120K images
- Cityscapes: urban street, 19 classes; dual-use — in-frame faces + plates feed de-identification too
- Mapillary Vistas: global street-level, 66+ classes; geographic + de-identification overlap
- SA-1B: 11M images / 1.1B class-agnostic masks; warm-starts the dense mask head

> The target is a per-patch __class map__ aligned to the encoder output grid.
> SA-1B is class-agnostic (mask-head pretraining, not semantics); the street corpora are shared with de-identification, so one download feeds both dense heads.

[ade20k]: https://groups.csail.mit.edu/vision/datasets/ADE20K/
[cocostuff]: https://github.com/nightrome/cocostuff
[cityscapes]: https://www.cityscapes-dataset.com/
[mapillary]: https://www.mapillary.com/dataset/vistas
[sa1b]: https://ai.meta.com/datasets/segment-anything/

## Video

Captioned clips train the video-text contrastive objective.

| Dataset                                                                | Role                                 | Format                        | Epochs |
| ---------------------------------------------------------------------- | ------------------------------------ | ----------------------------- | -----: |
| ✔ [MSR-VTT][msrvtt]                                                    | video-text                           | parquet                       |      3 |
| ✔ [WebVid-10M][webvid]                                                 | video-text                           | WebDataset → parquet          |      — |
| ✔ [Panda-70M][panda70m]                                                | video-text                           | WebDataset → parquet          |      — |
| ✔ [Kinetics-400][kinetics]                                             | video, action                        | tar.gz → parquet              |      — |
| ✔ [DiDeMo][didemo]                                                     | video-text                           | tar → parquet                 |      3 |
| ✔ [MeViS][mevis]                                                       | video-text                           | frames → parquet              |      — |
| ✔ [VATEX][vatex]                                                       | video-text                           | YouTube fetch → parquet       |      — |
| ✔ [ActivityNet Captions][activitynet]                                  | video-text                           | YouTube fetch → parquet       |      3 |
| ✔ [MSVD][msvd]                                                         | video-text                           | zip → parquet                 |      3 |
| ✔ [TVPReid][tvpreid]                                                   | video-text, person re-identification | mp4 → parquet                 |      3 |
| ✔ [BodyCam-VQA][bodycam]                                               | video-text                           | zip → parquet                 |      — |
| ✔ [AVA][ava]                                                           | video, action                        | S3 → parquet                  |      3 |
| ✔ [Real Life Violence][rlv]                                            | safety, video                        | zip → parquet                 |      — |
| ✔ [UCF-Crime][ucfc]                                                    | safety, video-text                   | zip → parquet                 |      3 |
| ✔ [Nexar][nexar]                                                       | safety, video                        | mp4 → parquet                 |      — |
| ✔ [MRVS][mrvs]                                                         | safety, video-text                   | mp4 → parquet                 |      — |
| ✔ [HMDB-51][hmdb51]                                                    | video, action                        | avi → parquet                 |      — |
| ✔ [Shoplifting][shoplifting]                                           | safety, video                        | zip → parquet                 |      — |
| ✔ [CaReBench][carebench]                                               | video-text                           | zip → parquet                 |      — |
| ✔ [VideoDetailCaption][vdc]                                            | video-text                           | zip → parquet                 |      — |
| ✔ [MEVID][mevid]                                                       | surveillance, video                  | S3 → parquet                  |      — |
| ✔ [MEVA][meva]                                                         | surveillance, video, activity        | S3 → parquet                  |      — |
| ✔ [Charades][charades]                                                 | video-text, action                   | zip → parquet                 |      3 |
| ✔ [XD-Violence][xdv]                                                   | safety, video                        | mp4 → parquet                 |      — |
| ✔ [RWF-2000][rwf2000]                                                  | safety, video                        | tar.gz → parquet              |      — |
| ✔ [DiDeMo moments][didemo]                                             | video-text                           | tar → parquet                 |      3 |
| ✔ [PE-Video][pevideo]                                                  | video-text                           | tar → parquet                 |      3 |
| ✔ [LoVR][lovr]                                                         | video-text                           | split tar.gz → parquet        |      3 |
| ✔ [FineVideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo) | video-text                           | parquet → parquet             |      2 |
| 🔜 [Something-Something v2][somethingv2]                               | video, action                        | webm → parquet                |      — |
| ✔ [HowTo100M][howto100m]                                               | video-text                           | YouTube fetch → parquet       |      — |
| 🔜 [HowToGround1M][howtoground1m] / [iGround][iground]                 | grounded video-text                  | JSONL → parquet               |      — |
| 🔜 [ViCaS][vicas]                                                      | grounded video-text                  | JSON/masks → parquet          |      — |
| 🔜 [VideoRefer-700K][videorefer]                                       | region-video-text                    | JSON/video archives → parquet |      — |
| 🔜 [BOSTVG][bostvg]                                                    | multi-object video grounding         | video ZIP/JSON → parquet      |      — |

- MSR-VTT: 9K clips, \~20 captions each ¹ ⁸
- WebVid-10M: 10M caption → clip pairs ²
- Panda-70M: captioned clips, testing split staged ²
- Kinetics-400: 400 action classes as captions ²
- DiDeMo: \~10K Flickr clips, \~4 ordered moment captions each ⁴
- MeViS: \~2K clips, \~33K referring motion expressions ⁵
- VATEX: \~29K clips, 20 captions each (10 EN + 10 ZH) ⁶
- ActivityNet Captions: \~15K videos, \~3.65 dense captions each ⁶ ⁸
- MSVD: 1,300 train and validation clips, \~40 captions each ⁷
- TVPReid: 5,739 surveillance tracklets, 2 appearance-and-action descriptions each ⁷
- BodyCam-VQA: 288 one-minute police body-camera videos, WhisperX utterances as captions ⁷
- AVA: 235 films, minutes 15 to 30 captioned by per-second atomic actions ⁷
- Real Life Violence: 2,000 street clips, fight or non-violent ⁷
- UCF-Crime: 1,544 surveillance videos captioned by UCA's 19K time-stamped sentences ⁷
- Nexar: 1,500 dashcam videos, collision or near-miss spans and driving conditions ⁷
- MRVS: 20 long public-safety recordings, 170 timed events ⁷
- HMDB-51: 6,766 clips over 51 actions, uncaptioned, the action and file-name tags as grounding ⁷ ⁸
- Shoplifting: 855 store-camera clips, uncaptioned, no per-video label in the release ⁷
- CaReBench: 1,000 videos with detailed, spatial and temporal human captions, events and objects as grounding ⁷
- VideoDetailCaption: 499 ActivityNet videos with one detailed description each ⁷
- MEVID: 289 five-minute 1080p recordings, uncaptioned, site and camera as grounding ⁷
- MEVA: 3,956 five-minute 1080p recordings, uncaptioned, 37 ActEV activities on 1,456 of them as grounding ⁷
- Charades: 7,985 training videos of indoor activity, crowd-written descriptions as captions, 157 timed actions, scene and objects as grounding ⁷
- XD-Violence: 3,950 training videos, filename labels as captions and grounding ⁷
- RWF-2000: 1,600 five-second surveillance clips, fight or non-fight, Motion JPEG transcoded ⁷
- DiDeMo moments: 8,395 Flickr videos cut into clips captioned by the moments they show, via `download_didemo_clips.py` ⁷
- PE-Video: \~196K motion-centred stock videos, \~104K of them with captions corrected by people, keyword grounding ⁷
- LoVR: 467 long videos as 40K captioned scenes ⁷
- FineVideo: 43K YouTube videos streamed a few Parquet files at a time, timed activity and scene captions, props and content categories as grounding ⁷
- Something-Something v2: temporal action, 220K clips
- HowTo100M: \~136M narrated clips, per-clip ASR captions ³
- HowToGround1M / iGround: automatic / manual box supervision; media acquired separately; CC BY-NC-SA 4.0, non-commercial
- ViCaS: captions and tracked masks; official release excludes videos; repository CC0, dataset card CC variant and source-video terms need clarification
- VideoRefer-700K: Panda media included, other source-media coverage unverified; Apache-2.0 tag conflicts with Panda-70M non-commercial research terms
- BOSTVG: 10,018 videos with tube annotations; research-only per paper, no explicit release license

> ¹ Fetched and repacked on demand via `uv run scripts/datasets/download_msrvtt.py` (its media-fetch downloader) because the license blocks redistribution.
> ² Repacked to parquet by the `webdataset` source kind (Panda-70M's tars); WebVid's Parquet is read as `fetch_downloads_by_ranges source webvid-10m` fetches it.
> ³ Acquired via `uv run scripts/datasets/download_howto100m.py`.
> HMDB-51 (`uv run scripts/datasets/download_hmdb51.py`) is kept only as a small video smoke test, not a training corpus.
> ⁴ The per-moment descriptions are packed into a `captions` list<string> by the `webdataset` source kind, which muxes the MP4 tars to parquet inline; no external fetch.
> ⁵ The `webdataset` source kind re-encodes each clip's JPEG frames to MP4 (ffmpeg) and packs the referring motion expressions into a `captions` list<string>.
> ⁶ Fetched on demand from YouTube by its media-fetch downloader.
> ⁷ Cut into keyframe-aligned clips of about 10 s, as [Packing Shards](#packing-shards) describes, or by `scripts/datasets/repack_video_clips.py`.

`repack_video_clips.py` stream-copies each clip, or first transcodes it to 8-bit H.264 when the codec is outside `video_codec_t` or deeper than 8 bits.
It names the rows of each shard itself, as `pack_downloads_into_shards` does.
Clips some description overlaps go to `clips-*` shards and the rest to `uncaptioned-*`, with labels in a `grounding` column.
Sources are cut, uploaded and retired in batches of at most 30 GB with `--bucket` and `--retire-with`.
> An official test or validation split, where the release has one, is held out of training and packed apart into `<set>-heldout` shards by the same downloader with `--held-out`, or as a set of its own by `pack_downloads_into_shards clips`.
> ⁸ `download_msrvtt_clips.py` and `download_activitynet_captions_clips.py` cut the mirrors that ship the videos into the same clip shards; HMDB-51 is cut from its original release.

The dense masks are dropped (mask-head loader out of scope), and expressions refer to sub-clip object motion, so treat MeViS as supplementary video-text rather than a precision benchmark.
The downloaders are `uv run scripts/datasets/download_vatex.py` / `uv run scripts/datasets/download_activitynet_captions.py`, because the media is not redistributable.

An in-batch shuffle synthesizes rerank negatives.
The media-fetch downloader repacks Kinetics-400's CSV-joined action label, and WebVid is Shutterstock-licensed stock video.
The HowTo100M downloader streams a bounded per-clip ASR-caption parquet index (`bpiyush/howto100m_captions_with_verb_nouns`, capped by `--index-cap` / `$UFORM_INDEX_CAP` windows), then fetches an H.264 mp4 per window via `acquire_clips` (rank/world split); bulk YouTube fetch needs `yt-dlp` cookies.

[msrvtt]: https://huggingface.co/datasets/friedrichor/MSR-VTT
[didemo]: https://github.com/LisaAnne/LocalizingMoments
[mevis]: https://github.com/henghuiding/MeViS
[vatex]: https://eric-xw.github.io/vatex-website/
[activitynet]: https://cs.stanford.edu/people/ranjaykrishna/densevid/
[msvd]: https://huggingface.co/datasets/friedrichor/MSVD
[tvpreid]: https://huggingface.co/datasets/bassatbassat/TVPReid
[bodycam]: https://huggingface.co/datasets/BodyCam-VQA/BWC-VideoText-359
[ava]: https://research.google.com/ava/
[rlv]: https://huggingface.co/datasets/34data/real-life-violence
[nexar]: https://huggingface.co/datasets/akhil0790/nexar_collision_prediction
[mrvs]: https://huggingface.co/datasets/Puqi7/MRVS_anomaly_long_video_dataset
[rwf2000]: https://huggingface.co/datasets/DanJoshua/RWF-2000
[pevideo]: https://huggingface.co/datasets/facebook/PE-Video
[lovr]: https://huggingface.co/datasets/debugger123/LoVR-benchmark
[hmdb51]: https://huggingface.co/datasets/CVML-TueAI/HMDB51
[shoplifting]: https://huggingface.co/datasets/34data/shoplifting-videos
[carebench]: https://huggingface.co/datasets/MCG-NJU/CaReBench
[vdc]: https://huggingface.co/datasets/lmms-lab/VideoDetailCaption
[mevid]: https://github.com/Kitware/MEVID
[meva]: https://mevadata.org/
[charades]: https://prior.allenai.org/projects/charades
[webvid]: https://github.com/m-bain/webvid
[panda70m]: https://snap-research.github.io/Panda-70M/
[kinetics]: https://github.com/cvdfoundation/kinetics-dataset
[somethingv2]: https://developer.qualcomm.com/software/ai-datasets/something-something
[howto100m]: https://www.di.ens.fr/willow/research/howto100m/
[howtoground1m]: https://huggingface.co/datasets/ekazakos/HowToGround1M
[iground]: https://huggingface.co/datasets/ekazakos/iGround
[vicas]: https://github.com/Ali2500/ViCaS
[videorefer]: https://huggingface.co/datasets/DAMO-NLP-SG/VideoRefer-700K
[bostvg]: https://huggingface.co/datasets/Jelly3000/OmniSTVG

## Audio

UForm carries no custom audio kernels, and no GPU audio codec exists across the NVIDIA, AMD, and Intel SDKs.
Audio is decoded host-side to mono Float32 PCM via libav, resampled, and cut into raw frames of `chunk_samples` samples, one frame per token, since the spectral frontend is a learned first layer of the encoder.
AudioCaps and AudioSet are read through `audio_loader_parquet_t`; VGGSound is on the roadmap.
| Dataset                  | Role                  | Format                  | Epochs |
| ------------------------ | --------------------- | ----------------------- | -----: |
| ✔ [AudioCaps][audiocaps] | audio + text          | parquet                 |      3 |
| ✔ [Clotho v2][clotho]    | audio + text          | WAV → parquet           |      3 |
| ✔ [Freesound][freesound] | audio + text          | MP3 → parquet           |      3 |
| ✔ [Auto-ACD][autoacd]    | audio + text          | YouTube fetch → parquet |      — |
| ✔ [AudioSet][audioset]   | audio + labels        | parquet                 |      — |
| 🔜 [VGGSound][vggsound]  | video + audio + label | video → parquet         |      — |

- AudioCaps: 50K captioned clips ¹; research
- Clotho v2: 6,974 clips × 5 human captions ³; research
- Freesound: 152K clips with their uploaders' descriptions, without the sounds of Clotho; each clip keeps its own license
- Auto-ACD: 1.9M captioned clips ⁴; research
- AudioSet: 2M clips ²; CC BY 4.0
- VGGSound: clean audio-visual; CC BY 4.0

> ¹ WAV/PCM payloads decoded by `AudioParquetLoader` → `AudioDecoderPool.decode_clip_tape_to_logmel`.
> ² Parquet payloads with event labels joined into the contrastive text.
> Fetched by `fetch_downloads_by_ranges source audioset` and capped with `--files N`.
> The curated `bal_train` and `eval` splits (~48 GB) sort first, so a cap takes them before `unbal_train` (2.2 TB).
> ³ The five human captions per clip are packed into a `captions` list<string> by the `webdataset` source kind; WAV audio bytes ship inline, so no external fetch is needed.
> ⁴ Fetched on demand from YouTube via `uv run scripts/datasets/download_auto_acd.py` (its media-fetch downloader, bestaudio → mp3 per clip).

Real-world yield is ~60-80% (dead / private / geo-blocked / bot-gated IDs are dropped and audited in each build's `fetch_manifest.json`, never silently truncated); research-only under YouTube's Terms of Service.
That is because the audio is not redistributable; ~60-80% yield, audited in `fetch_manifest.json`; research-only under YouTube ToS.

[audiocaps]: https://audiocaps.github.io/
[clotho]: https://zenodo.org/records/4783391
[freesound]: https://huggingface.co/datasets/benjamin-paine/freesound-laion-640k-commercial-16khz-full
[autoacd]: https://huggingface.co/datasets/Loie/Auto-ACD
[audioset]: https://research.google.com/audioset/
[vggsound]: https://www.robots.ox.ac.uk/~vgg/data/vggsound/

## 3D Meshes

A future modality with nothing staged yet, so the corpus and its loader will land together.
The two text-richest options:

- 🔜 [Objaverse-XL][objaverse] + [Cap3D][cap3d]: mesh → parquet; \~10M meshes, \~660K with \~10-word captions ¹; mixed, Cap3D subset CC0 / CC BY; epochs —
- 🔜 [ABO][abo]: mesh → parquet; \~398K products with full e-commerce text ²; CC BY-NC 4.0; epochs —

> ¹ Sketchfab / Thingiverse / Smithsonian descriptions of varied quality, plus the uniform Cap3D LLM-caption layer.
> ² Title, multi-paragraph description, feature list, dimensions, brand, and category.

[objaverse]: https://objaverse.allenai.org/
[cap3d]: https://huggingface.co/datasets/tiange/Cap3D
[abo]: https://amazon-berkeley-objects.s3.amazonaws.com/index.html

## Robotics / VLA

Vision-language-action trajectories, for which UForm has no trainer yet.
Neither is staged; both need an RLDS → parquet repacker plus a trajectory loader.

- 🔜 [DROID][droid]: image+text+action; RLDS → parquet ¹; 1K-trajectory subset; epochs —
- 🔜 [Open-X-Embodiment][openx]: image+text+action; RLDS → parquet; umbrella robotics corpus DROID belongs to; epochs —

> ¹ The 1K subset is acquired via `uv run scripts/datasets/download_droid.py` (the `hf_snapshot` source kind).

Episodes ship as TFDS/RLDS TFRecord, so the repacker needs a `tensorflow`/`tfds` step to flatten trajectories into `[image, instruction, action]` rows — heavier than the existing tar/JSONL repackers.

[droid]: https://droid-dataset.github.io/
[openx]: https://robotics-transformer-x.github.io/

## Multimodal Scenes

Video paired with audio, dialogue, narration, or sensor streams, for scene-level understanding and reconstruction — a future tier whose candidate set is below.
VGGSound and AudioSet (see Audio) also serve here in their audio-visual role.

| Dataset                          | Role                                            | Format          | Epochs |
| -------------------------------- | ----------------------------------------------- | --------------- | -----: |
| 🔜 [HD-VILA-100M][hdvila]        | video + audio + ASR                             | video → parquet |      — |
| 🔜 [Ego4D][ego4d]                | video + audio + speech + gaze + IMU + narration | video → parquet |      — |
| 🔜 [LSMDC][lsmdc]                | video + audio + audio-description + dialogue    | video → parquet |      — |
| 🔜 [Condensed Movies][condensed] | video + dialogue + plot summaries               | video → parquet |      — |

- HD-VILA-100M: 100M clips; MIT
- Ego4D: 3,670 hours; research
- LSMDC: 200 movies, 128K clips; research
- Condensed Movies: 33K clips, 3.6K movies; trailers public-domain

[hdvila]: https://github.com/microsoft/XPretrain/tree/main/hd-vila-100m
[ego4d]: https://ego4d-data.org/
[lsmdc]: https://sites.google.com/site/describingmovies/
[condensed]: https://www.robots.ox.ac.uk/~vgg/research/condensed-movies/

## Evaluation Probes

Pulled on demand for downstream metrics; never staged into the training mixtures.

### Image-Text

These probes measure image-text understanding and never train.

| Probe                      | Modality   | Use                                  |
| -------------------------- | ---------- | ------------------------------------ |
| [MMMU][mmmu]               | image-text | Multi-discipline reasoning           |
| [MMVet][mmvet]             | image-text | VLM capability probe                 |
| [Winoground][winoground]   | image-text | Compositional reasoning              |
| [SugarCrepe][sugarcrepe]   | image-text | Negation / swap / replace robustness |
| [RefCOCO / + / g][refcoco] | image-text | Referring-expression grounding       |
| [TextVQA][textvqa]         | image-text | OCR-aware question answering         |
| [OK-VQA][okvqa]            | image-text | Outside-knowledge question answering |
| COCO 2017 val              | image-text | Image-text retrieval recall smoke    |

[mmmu]: https://huggingface.co/datasets/MMMU/MMMU
[mmvet]: https://github.com/yuweihao/MM-Vet
[winoground]: https://huggingface.co/datasets/facebook/winoground
[sugarcrepe]: https://github.com/RAIVNLab/sugar-crepe
[refcoco]: https://github.com/lichengunc/refer
[textvqa]: https://textvqa.org/
[okvqa]: https://okvqa.allenai.org/

### Text Normalization

These probes measure grammatical error correction and normalization and never train.

| Probe                           | Modality | Use                                              |
| ------------------------------- | -------- | ------------------------------------------------ |
| [CoNLL-2014][conll]             | text     | GEC M ²/ERRANT F0.5 gold (gated NUCLE agreement) |
| [JFLEG][jfleg]                  | text     | GEC fluency GLEU (CC BY-NC-SA; eval only)        |
| [W\&I+LOCNESS][wilocness]       | text     | GEC ERRANT P/R/F0.5 (LOCNESS non-commercial)     |
| [ICDAR-2019 Post-OCR][icdar]    | text     | CER/WER reduction vs raw OCR                     |
| [LogHub-2.0 labeled][loghub]    | text     | log template / field-extraction accuracy         |
| [Birkbeck / Holbrook][birkbeck] | text     | small real-misspelling probe                     |
| noised-query MTEB-mini          | text     | the semantic-regularizer probe ¹                 |

> ¹ The decisive cell for the denoising A/B: clean vs keyboard-noised query retrieval, reading the treatment − control gap (it should widen exactly on noised queries), not the denoise loss.

[conll]: https://www.comp.nus.edu.sg/~nlp/conll14st.html
[jfleg]: https://huggingface.co/datasets/jhu-clsp/jfleg
[wilocness]: https://www.cl.cam.ac.uk/research/nl/bea2019st/
[icdar]: https://sites.google.com/view/icdar2019-postcorrectionocr
[birkbeck]: https://www.dcs.bbk.ac.uk/~roger/corpora.html

# Build-time corpus sources

The generator reads these files from disk. It never connects to a URL. Keep these files
outside the extension build. The OpenPhish snapshot contains live destinations. Treat it
as text data and avoid opening its links.

| Input | Origin and use |
| --- | --- |
| `openphish_feed.txt` | [OpenPhish community feed](https://openphish.com/feed.txt), 300 staged URLs. Author contexts are synthetic, and the URL labels come from the feed. Each URL contributes two probes. The contextual probe tests a lure and the neutral probe tests URL evidence. |
| `levelsio_usernames.txt` | [Blocked for AI Reply](https://blockedforaireply.levels.io/), 2,315 staged entries. Treat inclusion as a noisy community proxy. The reply text and account counts paired with the samples are authored and simulated. |
| `levelsio_removed_ids.txt` | 2,097 staged appeal-removal IDs from the same source. The usernames snapshot has handles and no numeric ID mapping. The two files cannot be joined reliably offline. The generator records the removals snapshot and does not add these IDs as positive examples or blocked accounts. |
| `benign_links.tsv` | Curated benign public references and X accounts. Observations are authored examples. Their text and account counts do not represent statements or metadata from the accounts. The sample includes legitimate deployments on shared hosts and substantive posts from builder accounts. |
| `scenarios.tsv` | Split-specific authored phishing lures, impersonation, promotional spam, overlapping slop and engagement bait, and hard negatives with similar language. Fictional thread identities and account metadata exercise the context fields. |
| Frozen v1 `ml/data` | Reuse the v1 labeled splits, including the previously curated provider rows embedded in those files. Leave out the v1 unlabeled corpus, which augments train families. |

The [UCI SMS Spam Collection](https://doi.org/10.24432/C5CC84) is by Tiago Almeida and
José Hidalgo (2011) and licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [official ZIP](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip)
was obtained on Beast on 2026-12-01. Its SHA-256 is
`1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3`.
The expected `SMSSpamCollection` member is tab-delimited UTF-8 data. The generator reads only
that member after checking the archive hash. It skips obvious web links and email addresses,
replaces long phone-number sequences, and retains one row per normalized eight-word prefix.
It uses 330 real spam messages for training and 650 disjoint messages with suppressed
labels for distillation. SMS spam serves as weak evidence for the spam head because the
source labels messages and does not identify automated X accounts.

The generator prioritizes locked eval when excluding cross-split collisions. It audits
normalized post text, URL identities, author and OP handles, @mentions, and template family
IDs. Domain ownership is approximated with the registrable suffix for ordinary domains
and separate tenants for the shared hosting providers in the source. Synthetic v1
`.example` domains may repeat, but their exact URL identities must stay within a split.
The audit can establish disjointness for these keys. It cannot establish that v1 prose was
absent from teacher pretraining or detect every semantic paraphrase.

Most OpenPhish URLs in this snapshot use shared hosting, including 177 of the 300 on
`pages.dev`. A large share of the X-style evaluation remains authored or derives from
the frozen v1 corpus. Report live-X quality separately if measured.

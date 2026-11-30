# Training data

`rings_confirmed.json` lists the Euclid DR1 ring galaxies confirmed by eye
from `scripts/find_rings.py` candidates (DR1's Zoobot ring column is empty).

`traced/<class>/` holds crude line drawings of real Euclid DR1 galaxies, made
by `scripts/trace_euclid.py`. Each galaxy is chosen and labelled with the DR1
Zoobot morphology catalogue, then traced from its VIS image: outline, bright
centre and any extra structure such as spiral arms. Euclid data:
ESA/Euclid/Euclid Consortium/NASA.

`ambiguous/<a>+<b>/` holds traced drawings that fit two classes equally well,
such as `elliptical+ring`: an elliptical traced as a circle with a tiny centre
looks just like a ring drawing. `train.py` trains these towards a 50/50
answer between the two classes, so the network shows both and answers "???".

Not committed (re-create with the commands below):

- `data/quickdraw/` holds part of Google's
  [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset)
  (CC BY 4.0): real people's doodles of cats, plus houses, cars, trees, fish,
  smiley faces, stars, flowers and bicycles, which train the "???" answer.
  Only doodles Quick, Draw! itself recognised are used.

  ```bash
  mkdir -p data/quickdraw
  for c in cat house car tree fish "smiley face" star flower bicycle; do
    n=1048575; [ "$c" = cat ] && n=3145727
    f="data/quickdraw/$(echo $c | tr ' ' _).ndjson"
    curl -s -r 0-$n "https://storage.googleapis.com/quickdraw_dataset/full/simplified/$(echo $c | sed 's/ /%20/g').ndjson" | sed '$d' > "$f"
  done
  ```
- `data/drawings/` holds drawings collected on the `/collect` page.
- `data/euclid_cache/` caches the raw Euclid cutouts for re-tracing.

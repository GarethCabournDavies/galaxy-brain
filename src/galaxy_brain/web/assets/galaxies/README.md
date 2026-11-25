Real galaxy photos for the verdict card, one folder per galaxy class:

    elliptical/  spiral/  edge_on/  ring/  cat/

`scripts/fetch_euclid.py` fills these from Euclid DR1 and records each
image's object ID, position, Zoobot confidence and credit in `credits.json`.
The display picks a random image from the predicted class's folder for every
run; a class with no images just shows text. An optional `weight` in
`credits.json` makes an image come up more often (default 1).

`cat/` holds photos of Cosmo and Smokey, the secret cats, with all metadata removed. Euclid images are credited
"ESA/Euclid/Euclid Consortium/NASA".

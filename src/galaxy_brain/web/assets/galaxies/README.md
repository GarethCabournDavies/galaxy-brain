Real galaxy photos for the verdict card, one folder per galaxy class:

    elliptical/  spiral/  edge_on/  ring/

`scripts/fetch_euclid.py` fills these from Euclid DR1 and records each
image's object ID, position, Zoobot confidence and credit in `credits.json`.
The display picks a random image from the predicted class's folder; a class
with no images just shows text. Euclid images are credited
"ESA/Euclid/Euclid Consortium/NASA".

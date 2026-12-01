"""Build a photography-genre evaluation set from the Unsplash Lite dataset (25k photos, thousands
of photographers, Unsplash licence, https://github.com/unsplash/datasets).

Labels come from people, not models: the photographer's own keywords, and the titles of collections
other Unsplash users filed the photo under. A photo is labelled with a genre when either says so:

  street      "street photography" (keyword or collection), or a collection named "street"/"streets"
  cinematic   "cinematic"/"cinematic photography"/"cinematic landscapes"... (keyword or collection)
  fine_art    "fine art", "fine art photography" (keyword or collection)
  landscape   "landscape photography" (keyword) or a collection named "landscape(s)"/"landscape photography"

Photos with two or more genres keep all of them (a cinematic landscape is both).

Usage:
  python tools/build_genre_set.py UNSPLASH_DIR OUT.json
    UNSPLASH_DIR holds keywords.tsv000, collections.tsv000 and photos.tsv000 from
    unsplash-research-dataset-lite-latest.zip
"""
import collections
import csv
import json
import re
import sys

csv.field_size_limit(10**9)

KEYWORDS = {
    "street": {"street photography", "streetphotography"},
    "cinematic": {"cinematic", "cinematic photography", "cinematography"},
    "fine_art": {"fine art", "fine art photography", "fineart", "fineartphotography"},
    "landscape": {"landscape photography", "landscapephotography"},
}
COLLECTIONS = {
    "street": re.compile(r"^(street|streets|street photography|street photos?|streetphotography)$"),
    "cinematic": re.compile(r"^cinematic( photography| pictures| landscapes| shots?| stills?)?$"),
    "fine_art": re.compile(r"^fine ?art( photography)?$"),
    "landscape": re.compile(r"^(landscape|landscapes|landscape photography)$"),
}


def build(src):
    labels = collections.defaultdict(set)
    source = collections.defaultdict(set)
    for r in csv.DictReader(open(f"{src}/keywords.tsv000", encoding="utf-8"), delimiter="\t"):
        if r.get("suggested_by_user") != "t":
            continue
        k = r["keyword"].strip().lower()
        for g, words in KEYWORDS.items():
            if k in words:
                labels[r["photo_id"]].add(g)
                source[r["photo_id"]].add("keyword")
    for r in csv.DictReader(open(f"{src}/collections.tsv000", encoding="utf-8"), delimiter="\t"):
        t = r["collection_title"].strip().lower()
        for g, rx in COLLECTIONS.items():
            if rx.match(t):
                labels[r["photo_id"]].add(g)
                source[r["photo_id"]].add("collection")
    meta = {}
    for r in csv.DictReader(open(f"{src}/photos.tsv000", encoding="utf-8"), delimiter="\t"):
        if r["photo_id"] in labels:
            meta[r["photo_id"]] = {"photographer": r["photographer_username"], "url": r["photo_url"],
                                   "description": r["photo_description"] or r["ai_description"] or ""}
    return {p: {"genres": sorted(g), "from": sorted(source[p]), **meta.get(p, {})} for p, g in labels.items() if p in meta}


if __name__ == "__main__":
    out = build(sys.argv[1])
    json.dump(out, open(sys.argv[2], "w"), indent=0)
    per = collections.Counter(g for v in out.values() for g in v["genres"])
    who = {g: len({v["photographer"] for v in out.values() if g in v["genres"]}) for g in per}
    for g, n in per.most_common():
        print(f"{g:10s} {n:6d} photos by {who[g]} photographers")

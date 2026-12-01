# Searching by subject, feeling and movement

Type what you remember, the way you would say it. Press `/` from anywhere to jump to the search box.

## Describing a photo {#describing}

Literal searches describe what is in the picture: [a dog on the beach at sunset](#/search?q=a%20dog%20on%20the%20beach%20at%20sunset), [red umbrella in the rain](#/search?q=red%20umbrella%20in%20the%20rain). Names of people you have named in **People** and places work too: "Maria in Chania".

Conversational searches are understood as well: [I want to find street photography that brings about melancholy](#/search?q=I%20want%20to%20find%20street%20photography%20that%20brings%20about%20melancholy). Lumen keeps the subject (street photography) and the feeling (melancholy) and drops the rest.

## Feelings {#feelings}

Lumen knows twelve feelings, in English and Greek: joy, calm, love, awe, excitement, nostalgia, hope, melancholy, sadness, fear, anger and disgust. What a feeling looks like was learned from thousands of photos people labelled with emotions, not only from the word.

The **Photo / People / Both** switch next to a feeling decides where it should show:

- **Photo**: the mood of the whole picture (a foggy empty street can be melancholic with no one in it).
- **People**: the expressions on faces.
- **Both**: either.

## Movement, framing, atmosphere, colour {#slots}

Words about how a photo is made count too, and each becomes a pill under the search box:

- movement: [motion blur](#/search?q=motion%20blur), still, walking slowly, dynamic;
- framing: [a lone figure](#/search?q=a%20lone%20figure), crowd, empty scene, negative space;
- atmosphere: fog, rain, night, golden hour, overcast, snow;
- composition: [silhouette](#/search?q=silhouette), reflection, leading lines, symmetry, frame within a frame;
- genre: street, cinematic, fine art, landscape, architecture, portrait, documentary;
- colour: [black and white](#/search?q=black%20and%20white), muted colours, vibrant, complementary colours.

Click the × on a pill to search without it. Camera settings back these up quietly: a long exposure supports "motion blur", a fast shutter "frozen action", a late hour "night".

## Spot on, Strong and Possible {#tiers}

Results are grouped by how clearly they match:

- **Spot on**: the subject and the feeling (or every part you asked for) each match clearly on their own.
- **Strong**: clearly related.
- **Possible**: worth a look.

Scores are measured against your own library, so a tier means the same in a library of 300 photos or 300,000. Hover over a result, or open it, to see **why it matched**, part by part.

## Fine-tuning the results {#sliders}

The sliders above the results reweigh subject, feeling and movement instantly, without searching again. 👍 and 👎 on a result push the list towards or away from photos like it, and Lumen remembers them to learn your taste.

## Filters {#filters}

Camera, lens and date-range filters narrow any search or the Library. Colours can be added to a search ("mostly teal and orange"), and the camera button searches with a picture instead of words. Your own tags are searched with `#`: [#holidays](#/search?q=%23holidays).

## Closer look {#closer-look}

**Closer look** asks a vision-language model (Qwen2.5-VL, through Ollama) to check the top results of a search one by one. It is slower and optional. **Deep understanding** writes a description of the photos you choose, so later searches can use it.

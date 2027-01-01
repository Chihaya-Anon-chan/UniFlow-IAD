<div align="center">
<img src="../assets/uniflow.svg" width="100%" alt="UniFlow-IAD"/>

**[arXiv](https://arxiv.org/abs/2612.50087)　·　[PDF](https://arxiv.org/pdf/2612.50087)　·　[Code](../)　·　[Model](https://huggingface.co/ANONTOKYOInc/UniFlow-IAD)　·　[Dataset](https://huggingface.co/datasets/ANONTOKYOInc/UniFlow-IAD-Data)**
</div>

# Inspection and editing with one checkpoint

[![Inspection, grounding, repair and synthesis](static/images/teaser.png)](static/images/teaser.png)

**Interactive version** · Download or clone the repository, then open `docs/index.html` in a browser. Drag the slider across a defect, step through the inspection dialogues, or compare operating modes. No server or GPU is required.

## How it works

![Architecture and training](static/images/architecture.png)

## What should change?

The user can ask for a repair, request a new defect, or ask a follow-up question that should leave the image untouched. These examples show the decisions across two turns.

![Multi-turn dialogues](static/images/gallery_interact.png)

## Where is the defect?

![Visual grounding and diagnostic questions](static/images/gallery_understanding.png)

## What stays intact?

![Repair boundaries and non-target regions](static/images/gallery_repair_seam.png)

## How does synthesis compare?

![Defect synthesis on twelve materials](static/images/gallery_extra_gen.png)

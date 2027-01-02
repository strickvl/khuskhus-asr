# KhusKhus model license

Alex Strick van Linschoten releases the KhusKhus model contributions under [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/). See the [full license terms](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en).

This covers the Nepali fine-tune in `models/khuskhus-ne.tzf.gz`, the optional scoring files in `models/khuskhus-ne-lm/` and the separate research text models, tokenizers and settings in `models/khuskhus-accuracy/`, to the extent that rights in these contributions apply.

The same terms cover our experimental interview scorer in `models/khuskhus-ne-spoken/` and our transcript selector, including its learned coefficients and the adapted `style-bpe.pt` and `style-char.pt` text checkpoints. OmniASR and IndicConformer are separate downloads with their own terms.

When sharing the models or an adaptation, credit KhusKhus and the upstream contributors, link to the license, retain the notices and describe your changes. Share adaptations under the same license or a compatible license as provided in the terms.

## Suggested credit

[KhusKhus](https://huggingface.co/strickvl/khuskhus-asr) by Alex Strick van Linschoten, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The compact speech model adapts Telegram's Bengali TinyASR checkpoint for Nepali. See [NOTICE](https://github.com/strickvl/khuskhus-asr/blob/main/NOTICE) for training sources and upstream credits.

## Other components

The project code and Telegram's original TinyASR components use [Apache 2.0](https://github.com/strickvl/khuskhus-asr/blob/main/LICENSE). Third-party works retain their original terms. Setup downloads the Silero voice detector separately. The optional standalone executable embeds that detector alongside the compact speech model. OmniASR speech weights remain a separate download. No rights in your audio or transcripts are claimed by this project.

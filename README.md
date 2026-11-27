# lab-ocr

How well do pretrained OCR engines and small vision-language models read document pages with ink, white-out, burn, dust and stamp occlusions? Evaluated on 2,250 pages (25%) of the [OPRB](https://huggingface.co/datasets/kpurkayastha/OPRB) test set with ten metrics (`docs/metrics.md`).

```sh
just setup fetch split
just run qwen25vl
just agg
```

Lâm Chí Hào, 24127034. NLP course Lab#01, HCMUS.

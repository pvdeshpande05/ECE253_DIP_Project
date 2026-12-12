# Dataset

20 photos of food packaging labels, 5 per product type (bottle, can, carton, pack), taken
with real-world defects: glare, a curved label surface, or uneven lighting.

```
data/
  images/               <number>_<type>_bad.jpg|jpeg   photos that the pipeline processes
  ocr_transcriptions/   <same name>.txt                ground-truth text, one file per image
  reference_photos/     <number>_<type>_good.jpg|jpeg  clean photos of 14 labels, for viewing only
```

Truth files are looked up by image name: `12_bottle_bad.jpg` -> `12_bottle_bad.txt`.

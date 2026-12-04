# Third-Party Open-Source Attribution

This project builds on top of the following open-source repositories, models, and datasets:

1. **emilk/eframe_template** (`MIT OR Apache-2.0`)
   - Source: https://github.com/emilk/eframe_template
   - Used as the Rust + WebAssembly (`egui` / `eframe` + Trunk) frontend base in `frontend/`.

2. **bertiqwerty/rvimage** (`MIT OR Apache-2.0`)
   - Source: https://github.com/bertiqwerty/rvimage
   - Bounding-box domain structure (`BbF`) and interactive box hit-testing / viewport zoom-pan concepts in `frontend/src/bbox.rs` and `frontend/src/app.rs`.

3. **obss/sahi** (`MIT`)
   - Source: https://github.com/obss/sahi
   - Slicing Aided Hyper Inference (`get_sliced_prediction`, `get_slice_bboxes`, `GREEDYNMM`) powering tiled small-vehicle detection in `backend/detector.py`.

4. **dronefreak/visdrone-yolov8s** (`AGPL-3.0`, fine-tuned Ultralytics YOLOv8s)
   - Source: https://huggingface.co/dronefreak/visdrone-yolov8s
   - Pretrained VisDrone-DET aerial object detection weights used for vehicle inference.

5. **banu4prasad/VisDrone-Dataset** (`CC BY-NC-SA 3.0`)
   - Source: https://huggingface.co/datasets/banu4prasad/VisDrone-Dataset
   - Labeled VisDrone2019-DET validation images and ground-truth car bounding boxes used in the sparse vs. crowded MAE evaluation and preset scenes.

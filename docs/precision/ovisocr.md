# OvisOCR precision

The OvisOCR2 and OvisOCR3 packs convert the text projections, FFN and output head to Q8_0. The vision tower's BF16 weights are stored as supplied by the checkpoint.

For BF16 vision matrix operations, inputs and weights are rounded and clamped to FP16, with accumulation in FP32. Native FP32 GEMMs remain FP32. The quality cost against a BF16 reference has not been measured. The [model guide](../models/ovisocr.md) reports the measured OCR comparison with 1Cat-vLLM, which used the checkpoint converted to FP16 rather than a BF16 reference.

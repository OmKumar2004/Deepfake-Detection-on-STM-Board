# Deepfake Detection on Embedded Systems (STM32F429ZI)

[Report](Report.pdf) · [Demo Video](https://drive.google.com/file/d/1dhSUGVZ3Tn3DOm_UkjfLdnbMZw8Sa7U0/view?usp=sharing)

This project runs a deepfake image classifier fully on-chip on an **ARM Cortex-M4F** microcontroller: the **STM32F429ZI Discovery** board, with 256 KB SRAM and 2 MB Flash. It needs no host PC and no external memory.

A ResNet-50 teacher is **distilled** into a tiny 3-layer CNN, exported to an **~8 KB TFLite** model and deployed with **X-Cube-AI**. The board classifies each face frame as real or fake and shows the result on its onboard LEDs.

## Highlights

| | |
|---|---|
| Target MCU | STM32F429ZI: Cortex-M4F @ 180 MHz, 256 KB SRAM, 2 MB Flash |
| Model file | `student_model_tiny.tflite`: **~8 KB** (1,610 params, float32) |
| On-chip RAM | **107.3 KB** (102.1 KB activations + 5.2 KB runtime) |
| On-chip Flash | **25.8 KB** (6.3 KB weights + 19.5 KB X-Cube-AI kernels) |
| Compute | ~1.11 M MACC per inference |
| Accuracy (val) | Teacher ResNet-50: **99.75%** · Student tiny CNN: **87.24%** |
| Dataset | [Celeb-DF](https://www.kaggle.com/datasets/ayushanand014/celeb-df), with frames resized to 64×64 |

## Pipeline

```
Celeb-DF frames (64x64)
        │
        ▼
ResNet-50 teacher (fine-tuned)      ── teacher_finetuner_64.py
        │  knowledge distillation (KL @ T=2, α=0.7 + CE)
        ▼
Tiny student CNN (.pth)             ── student_model_training_tiny.py
        │
        ▼
ONNX ──► TensorFlow ──► TFLite      ── model_to_onnx.py, onnx_to_tflite.py
        │
        ▼
X-Cube-AI (STM32CubeIDE) ──► C code + weights ──► STM32F429ZI
```

### Student architecture

```
Input 3×64×64
Conv3x3(3→4)  + ReLU + MaxPool2  → 4×32×32
Conv3x3(4→8)  + ReLU + MaxPool2  → 8×16×16
Conv3x3(8→16) + ReLU + MaxPool2  → 16×8×8
MaxPool2                         → 16×4×4
GlobalAvgPool → FC(16→2)         → [fake, real]
```

The 64×64 input and narrow channel widths were picked after about 15 distillation experiments. They were the main lever for keeping the activation buffer within the 256 KB SRAM budget.

## On-device inference

The firmware is in [DeepfakeDetector/Core/Src/main.c](DeepfakeDetector/Core/Src/main.c). It:

1. Creates and initializes the X-Cube-AI network (`ai_network_create` / `ai_network_init`) with a statically allocated, 4-byte-aligned activation buffer.
2. Loops over **12 test frames stored in Flash** as `uint8` HWC arrays ([image_data.c](DeepfakeDetector/Core/Src/image_data.c), 12,288 B each).
3. Converts each frame from HWC to CHW float and applies ImageNet mean/std normalization on-chip, using the M4F hardware FPU.
4. Runs `ai_network_run` and compares the two logits:
   - **PG13 (green LED)**: real
   - **PG14 (red LED)**: fake

   Each result is shown for 500 ms, followed by a 500 ms gap.

## Repository layout

```
DeepfakeDetector/              STM32CubeIDE project (open this in the IDE)
├── DeepfakeDetector.ioc       CubeMX config: PG13/PG14 GPIO, CRC, 180 MHz HCLK
├── Core/Src/main.c            Inference loop and LED output
├── Core/Src/image_data.c      12 embedded test images
└── X-CUBE-AI/App/             Generated network C code + generate report
Model_Knowledge_Distilation/
├── teacher_finetuner_64.py    Fine-tune ResNet-50 teacher at 64×64
├── student_model_training_tiny.py  Distill into the tiny student
├── model_to_onnx.py           PyTorch → ONNX
├── onnx_to_tflite.py          ONNX → TF SavedModel → TFLite
├── *_tiny.{pth,onnx,tflite}   Trained student artifacts
└── *.txt                      Training logs (teacher / student)
image_data_c_file_creator.py   Converts images/*.png into image_data.c
inference.ipynb                Host-side TFLite inference sanity check
images/, real/, fake/          Sample Celeb-DF frames used for testing
Report.pdf                     Full project report
report/                        LaTeX source of the report (Report.tex + figure)
```

## Reproducing

**1. Train and export the model.** This needs Python with PyTorch, torchvision, onnx, onnx-tf and TensorFlow.

```bash
cd Model_Knowledge_Distilation
# dataset expected at ./mydataset/{train,val}/images/<class>/...
python teacher_finetuner_64.py
python student_model_training_tiny.py
python model_to_onnx.py
python onnx_to_tflite.py
```

**2. Check it on the host (optional).** Run [inference.ipynb](inference.ipynb) against the images in `images/`, `real/` and `fake/`.

**3. Embed the test images.**

```bash
python image_data_c_file_creator.py   # writes image_data.c from images/image_{0..11}.png
```

Copy the output to `DeepfakeDetector/Core/Src/`.

**4. Build and flash.**

1. Open `DeepfakeDetector/` in **STM32CubeIDE** with the X-Cube-AI pack installed.
2. Import `student_model_tiny.tflite` in X-Cube-AI. Use no compression and the *balanced* optimization setting, then generate the code.
3. Build, and flash the STM32F429I-DISC board over ST-LINK. The LEDs then cycle through the 12 predictions.

## Notes

- No quantization is applied. The float32 model fits easily, and the M4F FPU handles the math.
- Accuracy drops from 99.75% to 87.24% because of the 64×64 input and the very small student. Training for longer or using int8 quantization to afford a wider network are natural next steps.

## License

See [LICENSE](LICENSE).

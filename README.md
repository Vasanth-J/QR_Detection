# QR Code Detection System

A robust QR code detection and decoding system using multiple detection strategies including OpenCV's QRCodeDetector, pyzbar, and contour-based methods with Non-Maximum Suppression (NMS).

## Features

- **Multi-strategy Detection**: Combines multiple detection methods for improved accuracy
  - OpenCV QRCodeDetector (multi and single detection)
  - Pyzbar library fallback
  - Contour-based detection for challenging cases
- **Multi-scale Detection**: Tests multiple image scales to detect QR codes of varying sizes
- **Non-Maximum Suppression**: Eliminates duplicate detections
- **QR Value Extraction**: Decodes QR code content when possible
- **Batch Processing**: Process entire directories of images
- **JSON Output**: Results saved in structured JSON format

## Installation

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/qr-detection.git
cd qr-detection
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training/Batch Processing

Process a directory of images and generate detection results:

```bash
python train.py
```

**Note**: Update the `img_dir` path in `train.py` to point to your image directory.

### Inference on Single Image

Detect QR codes in a single image:

```bash
python infer.py --image path/to/your/image.jpg
```

Optional arguments:
- `--image`: Path to input image (required)
- `--output`: Path to save output image with bounding boxes (optional)
- `--json`: Path to save JSON results (optional)
- `--iou_thresh`: IoU threshold for NMS (default: 0.3)

Example with all options:
```bash
python infer.py --image test.jpg --output result.jpg --json result.json --iou_thresh 0.3
```

## Output Format

The detection results are saved in JSON format:

```json
[
  {
    "image_id": "image1.jpg",
    "qrs": [
      {
        "bbox": [x_min, y_min, x_max, y_max],
        "value": "decoded_qr_content"
      }
    ]
  }
]
```

## Project Structure

```
qr-detection/
├── train.py              # Batch processing script
├── infer.py              # Single image inference script
├── requirements.txt      # Python dependencies
├── README.md            # Project documentation
└── submission_detection_demo.json  # Output results
```

## Detection Pipeline

1. **Primary Detection**: OpenCV's `detectAndDecodeMulti()` for multiple QR codes
2. **Multi-scale Fallback**: Tests 4 different scales (0.6x, 0.8x, 1.0x, 1.2x)
3. **Pyzbar Fallback**: Alternative decoder for difficult QR codes
4. **Contour-based Detection**: CLAHE enhancement + adaptive thresholding + contour detection
5. **NMS Post-processing**: Removes overlapping detections with configurable IoU threshold

## Configuration

You can modify detection parameters in the code:

- **NMS IoU Threshold**: Adjust `iou_thresh` parameter (default: 0.3)
- **Detection Scales**: Modify `scales` list in `detect_qrs()` function
- **Contour Area Threshold**: Change minimum area in contour detection (default: 800)
- **CLAHE Parameters**: Adjust `clipLimit` and `tileGridSize` for preprocessing

## Requirements

See `requirements.txt` for full list of dependencies. Main libraries:
- OpenCV (cv2)
- NumPy
- pyzbar (optional, for enhanced detection)

## Troubleshooting

**pyzbar not working on Windows:**
- Install zbar: Download from [zbar-tools](http://zbar.sourceforge.net/)
- Or install via: `pip install pyzbar[scripts]`

**Low detection rate:**
- Try adjusting image quality
- Ensure QR codes are clearly visible
- Modify detection scales
- Adjust NMS threshold

**Memory issues with large datasets:**
- Process images in batches
- Reduce image resolution before processing

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- OpenCV for QR code detection capabilities
- pyzbar library for robust QR decoding
- Community contributions and feedback

## Contact

For questions or issues, please open an issue on GitHub.
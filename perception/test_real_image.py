import cv2
import numpy as np
from pathlib import Path

from perception.edge_detection import detect_edges
from perception.tune_edges import tune_edges


if __name__ == "__main__":

    root_dir = Path(__file__).resolve().parent.parent

    image_path = root_dir / "data" / "real" / "runway_02.jpg"

    # Load real runway image
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Could not load {image_path}"
        )

    print("Original image shape:", image.shape)

    # Apply our existing edge detection pipeline
    edges, debug = detect_edges(
        image,
        low_threshold=50,
        high_threshold=150,
        kernel_size=5
    )

    # Calculate edge statistics
    edge_count = np.count_nonzero(edges)
    edge_density = edge_count / edges.size

    print("Edge pixels:", edge_count)
    print(f"Edge density: {edge_density:.2%}")

    # Overlay detected edges on the original image
    overlay = image.copy()
    overlay[edges > 0] = (0, 0, 255)

    # Save results
    output_dir = root_dir / "results" / "real"
    output_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output_dir / "gray.png"), debug["gray"])
    cv2.imwrite(str(output_dir / "blurred.png"), debug["blurred"])
    cv2.imwrite(str(output_dir / "edges.png"), edges)
    cv2.imwrite(str(output_dir / "overlay.png"), overlay)

    # Display results
    outputs = {
        "Original": image,
        "Grayscale": debug["gray"],
        "Gaussian Blur": debug["blurred"],
        "Canny Edges": edges,
        "Edge Overlay": overlay
    }

    for name, output in outputs.items():
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.imshow(name, output)
        cv2.resizeWindow(name, 960, 540)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Launch interactive parameter tuning
    tune_edges(image)

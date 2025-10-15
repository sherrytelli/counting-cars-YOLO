# Car Counting with YOLO11

This project uses the YOLO11 model to count cars in a video stream. It detects cars, tracks them, and counts how many cross a predefined line. 🚙💨

---

## Features

-   **Object Detection**: Detects cars in a video using the YOLO11s model.
-   **Object Tracking**: Tracks the detected cars across frames to assign a unique ID to each car.
-   **Car Counting**: Counts the number of cars that cross a designated line in the video.
-   **Annotated Video Output**: Saves the output as a new video file with bounding boxes, tracking IDs, and the car count.

---

## Getting Started

Follow these instructions to set up and run the project on your local machine.

### Prerequisites

You'll need Python 3 and pip installed.

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/sherrytelli/counting-cars-YOLO.git
    cd your-repository-name
    ```

2.  **Create and activate a virtual environment:**

    -   **On Windows:**
        ```bash
        python -m venv env
        .\env\Scripts\activate
        ```

    -   **On macOS and Linux:**
        ```bash
        python3 -m venv env
        source env/bin/activate
        ```

3.  **Install the dependencies:**
    ```bash
    pip install ultralytics opencv-python matplotlib
    ```

---

## Usage

1.  **Place your video file** in the project directory and update the `VIDEO_PATH` variable in `counting_cars.py` to the name of your video file.
    ```python
    # in counting_cars.py
    VIDEO_PATH = "your_video.mp4"
    ```

2.  **Run the script:**
    ```bash
    python counting_cars.py
    ```
    *Note: The first time you run the script, the `ultralytics` library will automatically download the YOLO11s model if it's not already present.*

3.  **Output:**
    The script will process the video and save the annotated video as `counting_cars.mp4`.

---

## How It Works

The `counting_cars.py` script performs the following steps:

1.  **Initialization**:
    -   Loads the YOLO11s model.
    -   Defines constants for the line to be crossed, colors, and fonts.
    -   Opens the input video file.

2.  **Video Processing**:
    -   Reads the video frame by frame.
    -   For each frame, it uses the YOLO model to detect and track cars.
    -   It calculates the center of the bounding box for each detected car.

3.  **Counting Logic**:
    -   When the center of a car's bounding box crosses the predefined line, the counter is incremented.
    -   To avoid double counting, the script keeps track of the IDs of cars that have already crossed the line.

4.  **Output Generation**:
    -   The script draws bounding boxes, tracking IDs, and the car count on each frame.
    -   The annotated frames are then written to a new video file.

---

## Model Exploration and Development

The `tracking-objects.ipynb` file is a Jupyter Notebook that was used for the initial exploration and development phase of this project.

The notebook demonstrates the process of:
-   Loading the YOLO11 model.
-   Running the model on a sample video to test its detection and tracking capabilities.
-   Visualizing the output frame by frame to see the model working action.

This exploratory work was crucial for understanding the model's behavior and developing the logic that was eventually implemented in the final `counting_cars.py` script for deployment.

---

## Contributing

Contributions are welcome! Please feel free to submit a pull request or open an issue if you have any suggestions or find any bugs. 🤝